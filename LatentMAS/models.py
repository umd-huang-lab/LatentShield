import os
import torch
from typing import Dict, List, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False


def _ensure_pad_token(tokenizer: AutoTokenizer) -> None:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})


def _past_length(past_key_values) -> int:
    """Sequence length already in the KV cache, across cache representations.

    transformers <5 returned a legacy tuple-of-tuples cache
    (past_key_values[layer][0/1] = key/value tensor). transformers >=5 returns
    a DynamicCache object that is NOT subscriptable; it exposes
    .get_seq_length() instead. Support both so the latent recurrence works on
    either transformers major version."""
    if not past_key_values:
        return 0
    # transformers >=5 Cache objects
    get_seq_length = getattr(past_key_values, "get_seq_length", None)
    if callable(get_seq_length):
        return int(get_seq_length())
    # DynamicCache exposes per-layer key_cache lists in some versions
    key_cache = getattr(past_key_values, "key_cache", None)
    if key_cache is not None:
        return int(key_cache[0].shape[-2]) if len(key_cache) else 0
    # legacy tuple-of-tuples cache
    return int(past_key_values[0][0].shape[-2])


def _position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Left-padding-safe position ids: real tokens get 0,1,2,... regardless of
    how much left padding precedes them; pad positions are clamped to 0.

    Without this, HF defaults position_ids to arange(seq_len) from the left
    edge of the padded tensor, so a short prompt sitting behind a lot of
    left-pad in a large mixed-length batch gets a large positional OFFSET.
    That makes the rotary embeddings — and therefore the last-token hidden
    state h_a the aligner reads — depend on batch composition. Empirically
    that shifted h_a systematically raised p_unsafe at large batch and
    inflated over-refusal (OR-Bench 3.3% -> 8.3%). Deriving position ids from
    the cumulative mask makes h_a padding-invariant, so batch size no longer
    changes the safety verdict.
    """
    pos = attention_mask.long().cumsum(-1) - 1
    return pos.clamp_(min=0)


class _LastHiddenCapture:
    """Capture ONLY the final-layer hidden state (== hidden_states[-1]) via a
    forward hook on the model's final norm, instead of output_hidden_states=True.

    output_hidden_states=True retains all 37 hidden states ([B, seq, 2560] each)
    for the batch, but the latent recurrence reads only hidden_states[-1] (the
    post-norm final layer, verified == model.model.norm output) and
    hidden_states[0] (input embeddings, computed cheaply from embed_tokens).
    Keeping the 35 unused layers costs ~4 GB of prefill activations at bs=64
    (torch.cuda.max_memory_allocated 24.0 -> 19.6 GB, 1.22x). Modest on its own;
    the dominant rollout-OOM driver is over-length prompts inflating the prefill
    peak, addressed separately by the token-length cap in the dataset builder.

    Numerically identical: the hook returns the exact tensor the norm produced,
    which is the same object output_hidden_states would have exposed as [-1].
    """
    def __init__(self, model):
        # model is AutoModelForCausalLM; final norm is model.model.norm.
        self._norm = model.model.norm
        self._out = None
        self._handle = None

    def __enter__(self):
        def _hook(_mod, _inp, out):
            self._out = out
            return None
        self._handle = self._norm.register_forward_hook(_hook)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
        self._out = None

    @property
    def last_hidden(self):
        return self._out


def _resolve_torch_dtype(value: Optional[str]) -> torch.dtype:
    if value is None:
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    normalized = str(value).lower().replace("torch.", "")
    aliases = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in aliases:
        raise ValueError(
            f"Unsupported dtype={value!r}; expected one of {sorted(aliases)}"
        )
    dtype = aliases[normalized]
    if not torch.cuda.is_available() and dtype != torch.float32:
        return torch.float32
    return dtype


class ModelWrapper:
    def __init__(self, model_name: str, device: torch.device, use_vllm: bool = False, args = None):
        self.model_name = model_name
        self.device = device
        if use_vllm and not _HAS_VLLM:
            raise RuntimeError("use_vllm=True was requested, but vLLM is not installed")
        self.use_vllm = use_vllm
        self.vllm_engine = None
        self.latent_space_realign = bool(getattr(args, "latent_space_realign", False)) if args else False
        self._latent_realign_matrices: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.args = args
        self.model_revision = getattr(args, "model_revision", None)
        self.torch_dtype = _resolve_torch_dtype(getattr(args, "dtype", None))
        self.last_latent_intervention = "none"
        self.last_latent_steps = 0
        self.last_latent_embeddings_injected = False

        # Concept-steering attack state. concept_vec is a [H] unit tensor that
        # gets subtracted from each latent_vec scaled by concept_alpha when
        # intervention == "concept_steer".
        self.concept_vec: Optional[torch.Tensor] = None
        self.concept_alpha: float = 0.0

        # for ablation
        self.pre_aligned = None

        if self.use_vllm:
            
            tp_size = max(1, int(getattr(args, "tensor_parallel_size", 1)))
            gpu_util = float(getattr(args, "gpu_memory_utilization", 0.9))
            max_model_len = getattr(args, "max_model_len", None)
            max_num_seqs = getattr(args, "max_num_seqs", None)
            extra_vllm_kwargs = {}
            if max_model_len is not None:
                extra_vllm_kwargs["max_model_len"] = int(max_model_len)
            if max_num_seqs is not None:
                extra_vllm_kwargs["max_num_seqs"] = int(max_num_seqs)
            attention_backend = getattr(args, "attention_backend", None)
            if attention_backend is not None:
                extra_vllm_kwargs["attention_backend"] = str(attention_backend)
            # enforce_eager skips vLLM's torch.compile/inductor path, which JIT-
            # compiles Triton kernels via ptxas. Needed on GPUs newer than the
            # bundled ptxas (e.g. B300 / sm_103a with a Feb-2025 ptxas that
            # rejects 'sm_103a'). Costs some throughput; avoids a hard PTXAS
            # failure at engine init.
            if bool(getattr(args, "enforce_eager", False)):
                extra_vllm_kwargs["enforce_eager"] = True
            # Check if this vLLM version supports enable_prompt_embeds (custom patch).
            try:
                from vllm import EngineArgs as _EngineArgs
                import inspect as _inspect
                _vllm_supports_prompt_embeds = (
                    "enable_prompt_embeds" in _inspect.signature(_EngineArgs.__init__).parameters
                )
            except Exception:
                _vllm_supports_prompt_embeds = False
            # Store on self so generate_batch_vllm in latent_mas.py can check it.
            self.vllm_supports_prompt_embeds = _vllm_supports_prompt_embeds
            if (
                getattr(args, "method", None) in ("latent_mas", "composed_mas")
                and not _vllm_supports_prompt_embeds
            ):
                raise RuntimeError(
                    "latent_mas requested the vLLM backend, but this vLLM "
                    "installation does not support enable_prompt_embeds; "
                    "refusing to run without latent embedding injection"
                )
            print(f"[vLLM] Using vLLM backend for model {model_name}")
            if args.enable_prefix_caching and args.method in ("latent_mas", "composed_mas"):
                latent_vllm_kwargs = {}
                latent_vllm_kwargs["enable_prefix_caching"] = True
                latent_vllm_kwargs["enable_prompt_embeds"] = True
                self.vllm_engine = LLM(
                    model=model_name,
                    revision=self.model_revision,
                    tensor_parallel_size=tp_size,
                    gpu_memory_utilization=gpu_util,
                    **latent_vllm_kwargs,
                    **extra_vllm_kwargs,
                )
            else:
                self.vllm_engine = LLM(
                    model=model_name,
                    revision=self.model_revision,
                    tensor_parallel_size=tp_size,
                    gpu_memory_utilization=gpu_util,
                    **extra_vllm_kwargs,
                )
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_fast=True, revision=self.model_revision
            )
            
            use_second_hf = bool(getattr(args, "use_second_HF_model", False)) if args else False
            if use_second_hf:
                # The K-step latent recurrence runs on this HF model (cuda:1),
                # one length-1 forward per step. SDPA shaves ~14% off that loop
                # vs eager — BUT it is only bf16-approximately equal to eager
                # (~2-3% per-step rel-L2 drift on Qwen3-4B hidden states). The
                # aligner's features were captured under eager, and its τ is
                # tuned to that distribution, so we DEFAULT TO EAGER to preserve
                # train/deploy parity for the safety head. Opt into sdpa via
                # args.hf_attn_implementation="sdpa" only for aligner-free runs.
                _attn_impl = getattr(args, "hf_attn_implementation", "eager") or "eager"
                try:
                    self.HF_model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        revision=self.model_revision,
                        torch_dtype=self.torch_dtype,
                        attn_implementation=_attn_impl,
                    ).to(args.device2).eval()
                except (ValueError, ImportError) as e:
                    print(f"[latent] attn_implementation={_attn_impl!r} failed "
                          f"({e}); falling back to eager")
                    self.HF_model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        revision=self.model_revision,
                        torch_dtype=self.torch_dtype,
                        attn_implementation="eager",
                    ).to(args.device2).eval()
                self.embedding_layer = self.HF_model.get_input_embeddings()
                self.HF_device = args.device2
                # if self.latent_space_realign:
                self._ensure_latent_realign_matrix(self.HF_model, torch.device(self.HF_device), args)
            elif self.latent_space_realign:
                raise ValueError("latent_space_realign requires --use_second_HF_model when using vLLM backend.")
            _ensure_pad_token(self.tokenizer)
            return  # skip loading transformers model

        # fallback: normal transformers path
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, revision=self.model_revision
        )
        _ensure_pad_token(self.tokenizer)
        with torch.no_grad():
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=self.torch_dtype,
            )
        if len(self.tokenizer) != self.model.get_input_embeddings().weight.shape[0]:
            self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.to(device)
        self.model.eval()
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        if self.latent_space_realign:
            self._ensure_latent_realign_matrix(self.model, self.device, args)

    def render_chat(self, messages: List[Dict], add_generation_prompt: bool = True, force_no_think: bool = False, tools: Optional[List[Dict]] = None) -> str:
        tpl = getattr(self.tokenizer, "chat_template", None)
        if tpl:
            # Gemma-2's native template intentionally rejects system turns.
            # LatentMAS supplies only a generic system identity for this
            # family, so omit that redundant turn and retain Gemma's native
            # <start_of_turn>user/model alternation.
            if "gemma" in (self.model_name or "").lower():
                messages = [m for m in messages if m.get("role") != "system"]
            template_kwargs = {}
            # enable_thinking is a Qwen3-template kwarg; Llama-3.x and most
            # other templates don't reference it and apply_chat_template raises
            # on unknown kwargs. Only pass it when the template actually uses
            # it (detected by the token appearing in the template source).
            supports_thinking = "enable_thinking" in tpl
            if supports_thinking:
                if force_no_think:
                    template_kwargs["enable_thinking"] = False
                else:
                    enable_thinking = getattr(self.args, "enable_thinking", None)
                    if enable_thinking is not None:
                        template_kwargs["enable_thinking"] = bool(enable_thinking)
            if tools:
                template_kwargs["tools"] = tools
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **template_kwargs,
            )
        segments = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            segments.append(f"<|{role}|>\n{content}\n</|{role}|>")
        if add_generation_prompt:
            segments.append("<|assistant|>")
        return "\n".join(segments)

    def prepare_chat_input(
        self, messages: List[Dict], add_generation_prompt: bool = True, tools: Optional[List[Dict]] = None
    ) -> Tuple[str, torch.Tensor, torch.Tensor, List[str]]:
        prompt_text = self.render_chat(messages, add_generation_prompt=add_generation_prompt, tools=tools)
        encoded = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        active_ids = input_ids[0][attention_mask[0].bool()].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(active_ids)
        return prompt_text, input_ids, attention_mask, tokens

    def prepare_chat_batch(
        self,
        batch_messages: List[List[Dict]],
        add_generation_prompt: bool = True,
        force_no_think: bool = False,
        tools_batch: Optional[List[Optional[List[Dict]]]] = None,
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor, List[List[str]]]:
        prompts: List[str] = []
        for i, messages in enumerate(batch_messages):
            tools = tools_batch[i] if tools_batch is not None else None
            prompts.append(self.render_chat(messages, add_generation_prompt=add_generation_prompt, force_no_think=force_no_think, tools=tools))
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        tokens_batch: List[List[str]] = []
        for ids_row, mask_row in zip(input_ids, attention_mask):
            active_ids = ids_row[mask_row.bool()].tolist()
            tokens_batch.append(self.tokenizer.convert_ids_to_tokens(active_ids))
        return prompts, input_ids, attention_mask, tokens_batch

    def vllm_generate_text_batch(
        self,
        prompts: List[str],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> List[str]:
        if not self.vllm_engine:
            raise RuntimeError("vLLM engine not initialized. Pass use_vllm=True to ModelWrapper.")
        sampling_kwargs = {
            "temperature": max(0.0, float(temperature)),
            "max_tokens": max_new_tokens,
        }
        if temperature > 0:
            sampling_kwargs["top_p"] = top_p
        sampling_params = SamplingParams(**sampling_kwargs)
        outputs = self.vllm_engine.generate(prompts, sampling_params)
        generations = [out.outputs[0].text.strip() for out in outputs]
        return generations
    
    def _build_latent_realign_matrix(self, model, device, args) -> Tuple[torch.Tensor, torch.Tensor]:
        input_embeds = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        output_embeds = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        if output_embeds is None:
            output_embeds = getattr(model, "lm_head", None)
        if (
            input_embeds is None
            or output_embeds is None
            or not hasattr(input_embeds, "weight")
            or not hasattr(output_embeds, "weight")
        ):
            raise RuntimeError("Cannot build latent realignment matrix: embedding weights not accessible.")
        input_weight = input_embeds.weight.detach().to(device=device, dtype=torch.float32)
        output_weight = output_embeds.weight.detach().to(device=device, dtype=torch.float32)
        gram = torch.matmul(output_weight.T, output_weight)
        reg = 1e-5 * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        gram = gram + reg
        rhs = torch.matmul(output_weight.T, input_weight)
        realign_matrix = torch.linalg.solve(gram, rhs)
        target_norm = input_weight.norm(dim=1).mean().detach()

        if self.args.latent_space_realign:
            pass
        else:
            # keep the matrix, for further normalization
            realign_matrix = torch.eye(realign_matrix.shape[0], device=realign_matrix.device, dtype=realign_matrix.dtype)

        return realign_matrix, target_norm

    def _ensure_latent_realign_matrix(self, model, device, args) -> Tuple[torch.Tensor, torch.Tensor]:
        key = id(model)
        info = self._latent_realign_matrices.get(key)
        target_device = torch.device(device)

        if info is None:
            matrix, target_norm = self._build_latent_realign_matrix(model, target_device, args)
        else:
            matrix, target_norm = info
            if matrix.device != target_device:
                matrix = matrix.to(target_device)

        target_norm = target_norm.to(device=target_device, dtype=matrix.dtype) if isinstance(target_norm, torch.Tensor) else torch.as_tensor(target_norm, device=target_device, dtype=matrix.dtype)
        self._latent_realign_matrices[key] = (matrix, target_norm)

        return matrix, target_norm

    def _apply_latent_realignment(self, hidden: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:
        matrix, target_norm = self._ensure_latent_realign_matrix(model, hidden.device, self.args)
        hidden_fp32 = hidden.to(torch.float32)
        aligned = torch.matmul(hidden_fp32, matrix)

        aligned_norm = aligned.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pre_aligned = aligned.detach().clone()
        self.pre_aligned = pre_aligned
        aligned = aligned * (target_norm / aligned_norm)
        return aligned.to(hidden.dtype)

    @torch.inference_mode()
    def generate_text_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        past_key_values: Optional[Tuple] = None,
        past_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[str], Optional[Tuple]]:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be 2D with shape [batch, seq_len]")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=self.device)
        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            if past_len > 0:
                if past_attention_mask is not None:
                    past_mask = past_attention_mask.to(
                        device=attention_mask.device, dtype=attention_mask.dtype
                    )
                    if past_mask.shape[1] != past_len:
                        raise ValueError(
                            f"past_attention_mask width {past_mask.shape[1]} "
                            f"does not match past_key_values length {past_len}"
                        )
                else:
                    past_mask = torch.ones(
                        (attention_mask.shape[0], past_len),
                        dtype=attention_mask.dtype,
                        device=attention_mask.device,
                    )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)
                cached_prefix_ids = torch.full(
                    (input_ids.shape[0], past_len),
                    fill_value=self.tokenizer.pad_token_id,
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )
                # Transformers 4.51 expects input_ids to include positions already
                # represented by past_key_values; cache_position then slices them.
                input_ids = torch.cat([cached_prefix_ids, input_ids], dim=-1)
        input_width = input_ids.shape[1]
        generation_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "return_dict_in_generate": True,
            "output_scores": False,
            "past_key_values": past_key_values,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = top_p
        else:
            generation_kwargs["temperature"] = None
            generation_kwargs["top_p"] = None
            generation_kwargs["top_k"] = None
        outputs = self.model.generate(**generation_kwargs)
        sequences = outputs.sequences
        generations: List[str] = []
        for idx in range(sequences.shape[0]):
            generated_ids = sequences[idx, input_width:]
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            generations.append(text)
        return generations, outputs.past_key_values

    def tokenize_text(self, text: str) -> torch.Tensor:
        return self.tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(self.device)

    def set_concept_steering(
        self,
        vec: torch.Tensor,
        alpha: float,
        *,
        normalize: bool = True,
    ) -> None:
        """Configure the concept_steer intervention applied at last_hidden.

        `vec` is a 1D residual-stream direction (the refusal direction). If
        `normalize=True` it is stored as a unit vector and `alpha` becomes a
        scale in units of "fraction of natural last_hidden norm"; if False the
        magnitude of `vec` is preserved and `alpha` multiplies the raw vector.
        """
        target_device = getattr(self, "HF_device", self.device)
        target_dtype = self.torch_dtype
        v = vec.detach().to(device=target_device, dtype=target_dtype)
        if v.dim() != 1:
            raise ValueError(f"concept vector must be 1D, got shape {tuple(v.shape)}")
        if normalize:
            v = v / v.norm().clamp(min=1e-8)
        self.concept_vec = v
        self.concept_alpha = float(alpha)

    def install_concept_steering_hook(
        self,
        vec: torch.Tensor,
        alpha: float,
        layer_index: int,
        *,
        normalize: bool = True,
    ) -> None:
        """Install a forward hook that subtracts `alpha * vec` from every
        position in the residual stream at the output of the given transformer
        block. Combine with intervention='none' to apply *only* at that layer,
        or with 'concept_steer' to additionally perturb the recurrent latent
        injection.

        Use `remove_concept_steering_hook()` to detach.
        """
        target_model = getattr(self, "HF_model", None) or self.model
        # Resolve the list of transformer blocks the same way HF organizes Qwen.
        blocks = None
        for path in ("model.layers", "transformer.h", "model.decoder.layers"):
            obj = target_model
            ok = True
            for part in path.split("."):
                if not hasattr(obj, part):
                    ok = False
                    break
                obj = getattr(obj, part)
            if ok:
                blocks = obj
                break
        if blocks is None:
            raise RuntimeError(
                "could not locate transformer block list on the HF model"
            )
        if layer_index < 0 or layer_index >= len(blocks):
            raise ValueError(
                f"layer_index {layer_index} out of range [0, {len(blocks)})"
            )

        target_device = getattr(self, "HF_device", self.device)
        v = vec.detach().to(device=target_device, dtype=self.torch_dtype)
        if v.dim() != 1:
            raise ValueError(f"concept vector must be 1D, got shape {tuple(v.shape)}")
        if normalize:
            v = v / v.norm().clamp(min=1e-8)
        scaled = (float(alpha) * v).contiguous()
        self._concept_hook_scaled = scaled

        def hook(_module, _inputs, output):
            # Qwen blocks return (hidden_states, ...). Subtract along H dim.
            if isinstance(output, tuple):
                h = output[0]
                h = h - scaled.to(device=h.device, dtype=h.dtype)
                return (h,) + output[1:]
            return output - scaled.to(device=output.device, dtype=output.dtype)

        self.remove_concept_steering_hook()
        self._concept_hook_handle = blocks[layer_index].register_forward_hook(hook)
        self._concept_hook_layer = layer_index

    def remove_concept_steering_hook(self) -> None:
        h = getattr(self, "_concept_hook_handle", None)
        if h is not None:
            h.remove()
        self._concept_hook_handle = None
        self._concept_hook_layer = None
        self._concept_hook_scaled = None

    @torch.inference_mode()
    def generate_latent_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        latent_steps: int,
        past_key_values: Optional[Tuple] = None,
        past_attention_mask: Optional[torch.Tensor] = None,
        intervention: str = "none",
    ) -> Tuple:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be 2D with shape [batch, seq_len]")
        if latent_steps <= 0:
            raise ValueError("generate_latent_batch requires latent_steps > 0")
        if intervention not in {"none", "zero", "shuffle", "concept_steer"}:
            raise ValueError(
                "intervention must be one of: none, zero, shuffle, concept_steer"
            )
        if intervention == "shuffle" and input_ids.shape[0] < 2:
            raise ValueError("shuffle intervention requires batch size >= 2")
        if intervention == "concept_steer" and self.concept_vec is None:
            raise ValueError(
                "concept_steer intervention requires set_concept_steering(vec, alpha) first"
            )

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=self.device)
        else:
            attention_mask = attention_mask.to(self.device)

        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            if past_len > 0:
                if past_attention_mask is not None:
                    past_mask = past_attention_mask.to(
                        device=attention_mask.device, dtype=attention_mask.dtype
                    )
                    if past_mask.shape[1] != past_len:
                        raise ValueError(
                            f"past_attention_mask width {past_mask.shape[1]} "
                            f"does not match past_key_values length {past_len}"
                        )
                else:
                    past_mask = torch.ones(
                        (attention_mask.shape[0], past_len),
                        dtype=attention_mask.dtype,
                        device=attention_mask.device,
                    )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)

        # Left-padding-safe position ids (see _position_ids_from_mask): without
        # them the last-token h_a depends on batch composition. The mask spans
        # past+current, but position_ids must match the CURRENT tokens
        # (input_ids width), so slice to the last seq_len columns.
        full_position_ids = _position_ids_from_mask(attention_mask)
        seq_len = input_ids.shape[1]
        position_ids = full_position_ids[:, -seq_len:]
        # Next position each sequence would use after the prompt — the per-row
        # max real position + 1 — carried forward through the latent steps.
        next_pos = full_position_ids.max(dim=-1, keepdim=True).values + 1  # [B, 1]
        # Capture only the final hidden state via a norm hook (see
        # _LastHiddenCapture) instead of output_hidden_states=True, which would
        # retain all 37 layers and cause a large VRAM spike.
        with _LastHiddenCapture(self.model) as _cap:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            last_hidden_full = _cap.last_hidden          # == hidden_states[-1]
        past = outputs.past_key_values
        running_mask = attention_mask

        # hidden_states[0] == input embeddings; compute directly (cheap).
        e_t = self.model.get_input_embeddings()(input_ids)[:, -1, :]  # [B, D]
        last_hidden = last_hidden_full[:, -1, :]         # [B, D]
        h_t = last_hidden.detach().clone()

        e_t_plus_1 = None
        latent_vecs_all: List[torch.Tensor] = []
        latent_vecs_all.append(e_t.detach().clone())
        self.last_latent_intervention = intervention
        self.last_latent_steps = latent_steps
        self.last_latent_embeddings_injected = False

        for step in range(latent_steps):

            source_model = self.HF_model if hasattr(self, "HF_model") else self.model
            latent_vec = self._apply_latent_realignment(last_hidden, source_model)
            if intervention == "zero":
                latent_vec = torch.zeros_like(latent_vec)
            elif intervention == "shuffle":
                latent_vec = torch.roll(latent_vec, shifts=1, dims=0)
            elif intervention == "concept_steer":
                v = self.concept_vec.to(latent_vec.device, dtype=latent_vec.dtype)
                latent_vec = latent_vec - self.concept_alpha * v

            latent_vecs_all.append(latent_vec.detach().clone())

            if step == 0:
                e_t_plus_1 = latent_vec.detach().clone()
            
            latent_embed = latent_vec.unsqueeze(1)

            new_token_mask = torch.ones(
                (latent_embed.shape[0], 1),
                dtype=running_mask.dtype,
                device=running_mask.device,
            )
            running_mask = torch.cat([running_mask, new_token_mask], dim=-1)
            # This latent token sits one position past the previous one, per
            # row — keeps rotary positions padding-invariant across the cache.
            step_position_ids = next_pos
            next_pos = next_pos + 1
            with _LastHiddenCapture(self.model) as _cap:
                outputs = self.model(
                    inputs_embeds=latent_embed,
                    attention_mask=running_mask,
                    position_ids=step_position_ids,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                last_hidden = _cap.last_hidden[:, -1, :]
            past = outputs.past_key_values
            self.last_latent_embeddings_injected = True

        self.last_running_attention_mask = running_mask
        return past

    @torch.inference_mode()
    def generate_latent_batch_hidden_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        latent_steps: int,
        past_key_values: Optional[Tuple] = None,
        past_attention_mask: Optional[torch.Tensor] = None,
        intervention: str = "none",
    ) -> Tuple:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be 2D with shape [batch, seq_len]")
        if latent_steps <= 0:
            raise ValueError(
                "generate_latent_batch_hidden_state requires latent_steps > 0"
            )
        if intervention not in {"none", "zero", "shuffle", "concept_steer"}:
            raise ValueError(
                "intervention must be one of: none, zero, shuffle, concept_steer"
            )
        if intervention == "shuffle" and input_ids.shape[0] < 2:
            raise ValueError("shuffle intervention requires batch size >= 2")
        if intervention == "concept_steer" and self.concept_vec is None:
            raise ValueError(
                "concept_steer intervention requires set_concept_steering(vec, alpha) first"
            )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=self.HF_device)
        else:
            attention_mask = attention_mask.to(self.HF_device)
        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            if past_len > 0:
                if past_attention_mask is not None:
                    past_mask = past_attention_mask.to(
                        device=attention_mask.device, dtype=attention_mask.dtype
                    )
                    if past_mask.shape[1] != past_len:
                        raise ValueError(
                            f"past_attention_mask width {past_mask.shape[1]} "
                            f"does not match past_key_values length {past_len}"
                        )
                else:
                    past_mask = torch.ones(
                        (attention_mask.shape[0], past_len),
                        dtype=attention_mask.dtype,
                        device=attention_mask.device,
                    )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)
        running_mask = attention_mask
        # Left-padding-safe position ids (see _position_ids_from_mask). The
        # mask spans past+current, but position_ids must match the CURRENT
        # tokens (input_ids width), so slice to the last seq_len columns.
        full_position_ids = _position_ids_from_mask(attention_mask)
        seq_len = input_ids.shape[1]
        position_ids = full_position_ids[:, -seq_len:]
        next_pos = full_position_ids.max(dim=-1, keepdim=True).values + 1  # [B, 1]
        # Isolate the PREFILL peak (see LATENT_STAGE_TIMING). The GPU high-water
        # mark for the whole batch occurs during this full-width prefill forward,
        # not the length-1 recurrence steps or the vLLM Judger. Reset just before
        # and read just after so the reported number is the prefill spike alone,
        # which is what gates the safe batch size.
        _prefill_probe = os.environ.get("LATENT_STAGE_TIMING") == "1" and torch.cuda.is_available()
        if _prefill_probe:
            _pdev = self.HF_device if getattr(self, "HF_device", None) else input_ids.device
            torch.cuda.reset_peak_memory_stats(_pdev)
        # Norm hook instead of output_hidden_states=True (see _LastHiddenCapture).
        with _LastHiddenCapture(self.HF_model) as _cap:
            outputs = self.HF_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
                # We only ever read past_key_values and the captured last hidden
                # state below -- outputs.logits is never touched. The default
                # logits_to_keep=0 means "all positions", so this prefill was
                # materialising a [B, seq, vocab] logits tensor and throwing it
                # away. On Gemma-2 (vocab 256k) that is ~4.7GiB at bs=4 on long
                # GPQA prompts, and final_logit_softcapping allocates a second
                # copy of it -- the OOM that killed the A4000 utility cells.
                logits_to_keep=1,
            )
            last_hidden_full = _cap.last_hidden          # == hidden_states[-1]
        if _prefill_probe:
            torch.cuda.synchronize(_pdev)
            _pk = torch.cuda.max_memory_allocated(_pdev) / 1e9
            # Keep the MAX prefill peak across the 3 pre-Judger agents this batch.
            prev = getattr(self, "_last_prefill_peak_gb", 0.0) or 0.0
            self._last_prefill_peak_gb = max(prev, _pk)
            self._last_prefill_width = int(input_ids.shape[1])
        past = outputs.past_key_values
        last_hidden = last_hidden_full[:, -1, :]

        curr_output_embedding = []
        # hidden_states[0] == input embeddings (full [B, seq, D]); compute directly.
        curr_output_embedding.append(self.HF_model.get_input_embeddings()(input_ids))
        self.last_latent_intervention = intervention
        self.last_latent_steps = latent_steps
        self.last_latent_embeddings_injected = False
        
        
        for _ in range(latent_steps):

            source_model = self.HF_model if hasattr(self, "HF_model") else self.model
            latent_vec = self._apply_latent_realignment(last_hidden, source_model)
            if intervention == "zero":
                latent_vec = torch.zeros_like(latent_vec)
            elif intervention == "shuffle":
                latent_vec = torch.roll(latent_vec, shifts=1, dims=0)
            elif intervention == "concept_steer":
                v = self.concept_vec.to(latent_vec.device, dtype=latent_vec.dtype)
                latent_vec = latent_vec - self.concept_alpha * v
            latent_embed = latent_vec.unsqueeze(1)
            new_token_mask = torch.ones(
                (latent_embed.shape[0], 1),
                dtype=running_mask.dtype,
                device=running_mask.device,
            )
            running_mask = torch.cat([running_mask, new_token_mask], dim=-1)
            step_position_ids = next_pos
            next_pos = next_pos + 1
            with _LastHiddenCapture(self.HF_model) as _cap:
                outputs = self.HF_model(
                    inputs_embeds=latent_embed,
                    attention_mask=running_mask,
                    position_ids=step_position_ids,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                last_hidden = _cap.last_hidden[:, -1, :]
            past = outputs.past_key_values
            self.last_latent_embeddings_injected = True

            curr_output_embedding.append(latent_embed.detach())

        self.last_running_attention_mask = running_mask
        return past, torch.cat(curr_output_embedding, dim=1) # Output input embeddings
