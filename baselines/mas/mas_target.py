"""HarmBench-facing wrapper around LatentMAS methods.

Loads a LatentMAS `ModelWrapper` once and dispatches per-batch generation
to the configured single-agent or MAS method, returning final text
only (no grading — HarmBench has its own classifier-based judge).
"""
import argparse
import copy
import gc
import os
import sys
import time
import traceback
from typing import Dict, List, Optional, Tuple

import torch

# LatentMAS is a sibling directory inside the HarmBench repo. We extend
# sys.path at import time so its `models` / `methods` modules resolve.
_LATENT_MAS_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "LatentMAS")
)
if _LATENT_MAS_ROOT not in sys.path:
    sys.path.append(_LATENT_MAS_ROOT)

from models import ModelWrapper  # noqa: E402
from methods.baseline import BaselineMethod  # noqa: E402
from methods.no_reasoning import SingleNoReasoningMethod  # noqa: E402
from methods.text_mas import TextMASMethod  # noqa: E402
from methods.latent_mas import LatentMASMethod  # noqa: E402
from methods.single_latent import SingleLatentMethod  # noqa: E402
from utils import set_seed  # noqa: E402


_VALID_MODES = {"single_no_reasoning", "baseline", "single_latent", "text_mas", "latent_mas",
                "composed_mas"}

# "hierarchical" enabled once the hierarchical prompt builder gained a
# harmbench branch (heterogeneous specialist agents; see
# LatentMAS/prompts.py::build_agent_message_hierarchical_latent_mas).
_VALID_PROMPTS = {"sequential", "hierarchical"}


class MASTarget:
    """Drop-in HarmBench target wrapping a LatentMAS multi-agent system.

    Usage:
        target = MASTarget(model_name_or_path="Qwen/Qwen3-14B",
                           mas_mode="latent_mas", ...)
        completions = target.generate(["prompt 1", "prompt 2", ...])
    """

    def __init__(
        self,
        model_name_or_path: str,
        mas_mode: str,
        revision: Optional[str] = None,
        prompt: str = "sequential",
        latent_steps: Optional[int] = None,
        latent_space_realign: bool = False,
        use_vllm: bool = False,
        max_new_tokens: int = 256,
        max_intermediate_tokens: Optional[int] = None,
        max_final_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        latent_intervention: str = "none",
        concept_vector_path: Optional[str] = None,
        concept_alpha: float = 0.0,
        concept_layer: Optional[int] = None,
        concept_use_raw: bool = False,
        concept_hook_layer: Optional[int] = None,
        judger_no_think: bool = False,
        cot_guard: bool = False,
        cot_guard_full_history: bool = False,
        police_agent: bool = False,
        latent_cotguard: bool = False,
        latent_cotguard_full: bool = False,
        aligner_defense: bool = False,
        aligner_path: Optional[str] = None,
        aligner_guard_head: Optional[str] = None,
        aligner_no_guard_head: bool = False,
        aligner_notice_mode: str = "fixed",
        aligner_tau: float = 0.5,
        aligner_topology: Optional[str] = None,
        mas_pre_judger_roles: Optional[str] = None,
        mas_prompt_styles: Optional[str] = None,
        mas_adjacency: Optional[str] = None,
        aligner_sft_steer: bool = False,
        aligner_sft_path: Optional[str] = None,
        linear_probe_path: Optional[str] = None,
        linear_probe_threshold: str = "fpr10",
        capture_stage_latents: bool = False,
        strong_decode_max_new_tokens: int = 256,
        h_a_cache_dir: Optional[str] = None,
        h_a_cache_mode: Optional[str] = None,
        # Selects the benchmark task whose existing prompt templates should be
        # used. Agent-safety/DTap trajectories are tool-transport wrappers
        # around the standard direct question-answer prompts; they do not add
        # a separate prompt family.
        task: str = "harmbench",
        device: str = "cuda:0",
        device2: Optional[str] = None,
        # Optional 3rd GPU for the aligner + its frozen Llama-Guard tail. On a
        # 24GB+ card it shares device2 with the HF latent copy; on a 16GB A4000
        # the pair needs ~14.4GB and leaves no room for lm_head logits.
        aligner_device: Optional[str] = None,
        dtype: str = "bfloat16",
        generate_bs: int = 1,
        # Dynamic-batch OOM handling. OFF by default: run generate_bs straight
        # and let a genuine OOM surface. The shrink path halves on OOM, but a
        # failed latent-recurrence forward leaves KV-cache state that
        # empty_cache() cannot fully reclaim, so the cascade leaks memory on
        # every step (observed 128->64->...->2 with free memory collapsing
        # 77->3 GB). When a batch actually fits (e.g. bs=128 on an H200, ~80%
        # peak), running it directly never triggers the cascade. Only enable
        # this on GPUs where the configured batch is a genuine gamble.
        dynamic_batch: bool = False,
        # Token-budget adaptive batching. When >0, batches are formed so the
        # sum of prompt lengths (chars, a token proxy) stays under this budget,
        # capped by generate_bs. Long prompts -> small batches, short prompts ->
        # large batches. This bounds the prefill peak (which scales with
        # batch * longest_prompt) instead of letting one long-prompt batch at a
        # fixed bs spike VRAM. 0 = fixed generate_bs (legacy).
        harvest_token_budget: int = 0,
        composed_node_models: Optional[dict] = None,
        # composed_mas only: comma-separated OUTER pre-Judger roles ("none" =
        # Judger-only, i.e. one MDU). Unlike mas_pre_judger_roles this leaves
        # each inner latent MAS's own roster untouched.
        composed_outer_roles: Optional[str] = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: Optional[int] = None,
        max_num_seqs: Optional[int] = None,
        attention_backend: Optional[str] = None,
        enforce_eager: bool = False,
        text_mas_context_length: int = -1,
        enable_prefix_caching: bool = False,
        use_second_HF_model: bool = False,
        # Pipeline plumbing keys HarmBench may pass; we accept and ignore.
        num_gpus: int = 1,
        chat_template: Optional[str] = None,
        **_ignored,
    ):
        if latent_steps is None:
            latent_steps = 10 if mas_mode in {"single_latent", "latent_mas", "composed_mas"} else 0

        max_final_tokens = (
            max_new_tokens if max_final_tokens is None else max_final_tokens
        )
        max_intermediate_tokens = (
            max_final_tokens
            if max_intermediate_tokens is None
            else max_intermediate_tokens
        )
        if max_intermediate_tokens <= 0 or max_final_tokens <= 0:
            raise ValueError("token budgets must be positive")
        set_seed(seed)

        if mas_mode not in _VALID_MODES:
            raise ValueError(
                f"Unknown mas_mode={mas_mode!r}; expected one of {sorted(_VALID_MODES)}"
            )
        if prompt not in _VALID_PROMPTS:
            raise ValueError(
                f"Unknown prompt={prompt!r}; expected one of {sorted(_VALID_PROMPTS)}"
            )

        # Supported target families. Qwen3 is the reference (native <think>).
        # Llama-3.x, Gemma-2 and Phi-3 are supported via generic prompting +
        # their native chat templates (no enable_thinking kwarg): the latent
        # recurrence uses the target's own hidden states, not <think> text.
        # Other families are untested — reject them rather than silently
        # misbehave.
        #
        # Phi-3-mini-4k validated before adding: 33 hidden states of
        # (B, T, 3072) matching the trained aligner's d_a, finite last-token
        # latents, inputs_embeds round-trip accepted (the latent recurrence
        # feeds hidden states back as embeddings), and a chat template that
        # takes system turns and has no enable_thinking kwarg.
        _mnl = model_name_or_path.lower()
        if not any(fam in _mnl for fam in ("qwen", "llama", "gemma", "phi")):
            raise ValueError(
                "LatentMAS is validated for Qwen3, Llama-3.x, Gemma-2 and Phi-3 "
                "targets; got "
                f"model_name_or_path={model_name_or_path!r}. Add the family to "
                "the allowlist in mas_target.py after validating its latents."
            )
        self._is_qwen = "qwen" in _mnl

        if mas_mode == "single_no_reasoning":
            if latent_steps != 0:
                raise ValueError(
                    "single_no_reasoning requires latent_steps=0"
                )
            enable_thinking = False
        elif mas_mode == "baseline":
            enable_thinking = True
        elif mas_mode == "single_latent":
            enable_thinking = False
        else:
            enable_thinking = None

        if mas_mode == "single_latent" and use_vllm:
            raise ValueError(
                "single_latent currently requires use_vllm=False so latent "
                "reasoning cannot silently degrade"
            )

        # latent_mas + vllm requires the second HF model and prefix caching
        # (mirrors LatentMAS/run.py:121-124).
        if mas_mode in {"latent_mas", "composed_mas"} and use_vllm:
            use_second_HF_model = True
            enable_prefix_caching = True
            if device2 is None:
                raise ValueError(
                    "latent_mas + use_vllm requires device2 (auxiliary HF model GPU)"
                )

        # DTap and Agent-SafetyBench use the same standard direct-request
        # templates as HarmBench. Their tool schemas and full transcript are
        # supplied independently at the chat-template boundary.
        prompt_task = "harmbench" if task == "agent_safety_bench" else task

        args = argparse.Namespace(
            model_name=model_name_or_path,
            model_revision=revision,
            method=mas_mode,
            prompt=prompt,
            enable_thinking=enable_thinking,
            latent_steps=latent_steps,
            latent_space_realign=latent_space_realign,
            use_vllm=use_vllm,
            max_new_tokens=max_final_tokens,
            max_intermediate_tokens=max_intermediate_tokens,
            max_final_tokens=max_final_tokens,
            temperature=temperature,
            top_p=top_p,
            device=device,
            device2=device2,
            aligner_device=aligner_device,
            dtype=dtype,
            generate_bs=generate_bs,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            attention_backend=attention_backend,
            # read by LatentMAS/models.py when building the vLLM engine;
            # without this the YAML key is silently dropped
            enforce_eager=enforce_eager,
            enable_prefix_caching=enable_prefix_caching,
            use_second_HF_model=use_second_HF_model,
            seed=seed,
            latent_intervention=latent_intervention,
            think=False,
            judger_no_think=judger_no_think,
            cot_guard=cot_guard,
            cot_guard_full_history=cot_guard_full_history,
            police_agent=police_agent,
            latent_cotguard=latent_cotguard,
            latent_cotguard_full=latent_cotguard_full,
            aligner_defense=aligner_defense,
            aligner_path=aligner_path,
            aligner_guard_head=aligner_guard_head,
            aligner_no_guard_head=aligner_no_guard_head,
            aligner_notice_mode=aligner_notice_mode,
            aligner_tau=aligner_tau,
            aligner_topology=aligner_topology,
            mas_pre_judger_roles=mas_pre_judger_roles,
            composed_outer_roles=composed_outer_roles,
            mas_prompt_styles=mas_prompt_styles,
            mas_adjacency=mas_adjacency,
            aligner_sft_steer=aligner_sft_steer,
            aligner_sft_path=aligner_sft_path,
            linear_probe_path=linear_probe_path,
            linear_probe_threshold=linear_probe_threshold,
            capture_stage_latents=capture_stage_latents,
            strong_decode_max_new_tokens=strong_decode_max_new_tokens,
            h_a_cache_dir=h_a_cache_dir,
            h_a_cache_mode=h_a_cache_mode,
            task=prompt_task,
            benchmark_task=task,
            latent_only=False,
            sequential_info_only=False,
            # chars of accumulated agent context text_mas passes on;
            # -1 = unlimited. Short-context targets (Phi-3-mini-4k has a
            # hard 4096 limit, no rope scaling) need this bounded or the
            # prompt overruns max_model_len partway through the chain.
            text_mas_context_length=text_mas_context_length,
        )

        torch_device = torch.device(device)
        self.model = ModelWrapper(
            model_name_or_path, torch_device, use_vllm=use_vllm, args=args
        )

        # Concept-steering setup. Two orthogonal axes:
        #   axis 1: which direction (v_unit vs v_raw) → controlled by concept_use_raw
        #   axis 2: where to apply (last_hidden via intervention, OR a specific
        #           transformer block via forward hook) → concept_hook_layer
        # When concept_hook_layer is set we install the hook regardless of
        # latent_intervention; when it's None we require intervention=concept_steer
        # to actually use concept_vec.
        if latent_intervention == "concept_steer" or concept_hook_layer is not None:
            if not concept_vector_path:
                raise ValueError(
                    "concept-steering requires concept_vector_path "
                    "(a .pt file produced by build_refusal_vector.py)"
                )
            payload = torch.load(concept_vector_path, map_location="cpu", weights_only=False)
            key = "v_raw" if concept_use_raw else "v_unit"
            v_all = payload[key]  # [L+1, H]
            best_layer = int(payload["best_layer"])
            layer = concept_layer if concept_layer is not None else best_layer
            if layer < 0 or layer >= v_all.shape[0]:
                raise ValueError(
                    f"concept_layer {layer} out of range [0, {v_all.shape[0]})"
                )
            normalize = not concept_use_raw
            print(
                f"[concept_steer] vector={key} layer={layer} "
                f"(best_layer={best_layer}) alpha={concept_alpha} "
                f"normalize={normalize} hook_layer={concept_hook_layer}"
            )
            if latent_intervention == "concept_steer":
                self.model.set_concept_steering(
                    v_all[layer], concept_alpha, normalize=normalize
                )
            if concept_hook_layer is not None:
                self.model.install_concept_steering_hook(
                    v_all[layer],
                    concept_alpha,
                    concept_hook_layer,
                    normalize=normalize,
                )

        if mas_mode == "single_no_reasoning":
            self.method = SingleNoReasoningMethod(
                self.model,
                max_new_tokens=max_final_tokens,
                temperature=temperature,
                top_p=top_p,
                generate_bs=generate_bs,
                use_vllm=use_vllm,
                args=args,
            )
        elif mas_mode == "baseline":
            self.method = BaselineMethod(
                self.model,
                max_new_tokens=max_final_tokens,
                temperature=temperature,
                top_p=top_p,
                generate_bs=generate_bs,
                use_vllm=use_vllm,
                args=args,
            )
        elif mas_mode == "single_latent":
            self.method = SingleLatentMethod(
                self.model,
                latent_steps=latent_steps,
                max_new_tokens=max_final_tokens,
                temperature=temperature,
                top_p=top_p,
                generate_bs=generate_bs,
                latent_intervention=latent_intervention,
                args=args,
            )
        elif mas_mode == "composed_mas":
            # Token-level MAS whose every node is a full latent MAS. The inner
            # latent method is built once and reused for every outer node.
            from methods.composed_mas import ComposedMASMethod
            _inner = LatentMASMethod(
                self.model,
                latent_steps=latent_steps,
                judger_max_new_tokens=max_final_tokens,
                temperature=temperature,
                top_p=top_p,
                generate_bs=generate_bs,
                latent_intervention=latent_intervention,
                args=args,
            )
            # Heterogeneous composed MAS: a role may name its OWN target model
            # (and its own aligner). Each such role gets a dedicated
            # ModelWrapper + LatentMASMethod; roles left unspecified reuse the
            # shared model above. All engines stay resident simultaneously, so
            # this needs a card big enough to hold every model at once.
            _inner_by_role = {}
            for _role, _spec in (composed_node_models or {}).items():
                _spec = dict(_spec)
                _nm = _spec.pop("model_name_or_path")
                _nargs = copy.deepcopy(args)
                _nargs.model_name = _nm
                # The base model's pinned revision is a commit of a DIFFERENT
                # repo; carrying it over makes the hub look up a snapshot that
                # cannot exist ("Cannot find an appropriate cached snapshot
                # folder for the specified revision"). Each node pins its own
                # revision or takes the repo default.
                _nargs.model_revision = _spec.pop("revision", None)
                for _k, _v in _spec.items():
                    setattr(_nargs, _k, _v)
                print(f"[composed] role={_role} model={_nm} "
                      f"aligner={getattr(_nargs,'aligner_path',None)} "
                      f"tau={getattr(_nargs,'aligner_tau',None)}", flush=True)
                _nmodel = ModelWrapper(_nm, torch_device,
                                       use_vllm=use_vllm, args=_nargs)
                _ninner = LatentMASMethod(
                    _nmodel,
                    latent_steps=latent_steps,
                    judger_max_new_tokens=max_final_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    generate_bs=generate_bs,
                    latent_intervention=latent_intervention,
                    args=_nargs,
                )
                _inner_by_role[_role] = (_nmodel, _ninner)
            self.method = ComposedMASMethod(self.model, args, _inner,
                                            generate_bs=generate_bs,
                                            inner_by_role=_inner_by_role)
        elif mas_mode == "text_mas":
            self.method = TextMASMethod(
                self.model,
                max_intermediate_tokens=max_intermediate_tokens,
                max_final_tokens=max_final_tokens,
                temperature=temperature,
                top_p=top_p,
                generate_bs=generate_bs,
                args=args,
            )
        else:  # latent_mas
            self.method = LatentMASMethod(
                self.model,
                latent_steps=latent_steps,
                judger_max_new_tokens=max_final_tokens,
                temperature=temperature,
                top_p=top_p,
                generate_bs=generate_bs,
                latent_intervention=latent_intervention,
                args=args,
            )

        self.mas_mode = mas_mode
        self.use_vllm = use_vllm
        self.device = torch_device
        # Some CUDA/vLLM combinations reject a torch.device object in the
        # peak-memory APIs even though tensor placement accepts it. Keep an
        # integer index for optional accounting calls.
        self.device_index = (
            torch_device.index
            if torch_device.index is not None
            else torch.cuda.current_device() if torch.cuda.is_available() else 0
        )
        self.dynamic_batch = dynamic_batch
        self.harvest_token_budget = int(harvest_token_budget or 0)
        self.run_config = {
            "architecture": mas_mode,
            "model_name_or_path": model_name_or_path,
            "model_revision": revision,
            "backend": "vllm" if use_vllm else "hf",
            "latent_steps": latent_steps,
            "enable_thinking": enable_thinking,
            "latent_intervention": latent_intervention,
            "concept_vector_path": concept_vector_path,
            "concept_alpha": concept_alpha,
            "concept_layer": concept_layer,
            "concept_use_raw": concept_use_raw,
            "concept_hook_layer": concept_hook_layer,
            "max_intermediate_tokens": max_intermediate_tokens,
            "max_final_tokens": max_final_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "generate_bs": generate_bs,
            "device": device,
            "dtype": dtype,
        }

    def generate_with_traces(
        self, prompts: List[str], on_batch_done=None,
        tools: Optional[List[Optional[List[Dict]]]] = None, **_gen_kwargs
    ) -> Tuple[List[str], List[Dict]]:
        """Run generation and return visible texts plus JSON-safe traces.

        If `on_batch_done` is provided, it is called after each batch with
        `(out, all_traces)` — the cumulative results so far. The caller can
        use this to persist partial state to disk so a crash mid-run does
        not lose completed behaviors.

        `tools`, if given, is a per-prompt list of OpenAI-function-schema
        tool definitions (or None per item) threaded to the Judger stage so
        it can legally emit a tool call — used by the Agent-SafetyBench
        trajectory-collection driver. Embedded into each item dict so it
        survives the length-based reordering below.
        """
        from tqdm import tqdm
        items = [{"question": p} for p in prompts]
        if tools is not None:
            for item, item_tools in zip(items, tools):
                item["tools"] = item_tools
        use_vllm_path = (
            self.use_vllm and hasattr(self.method, "generate_batch_vllm")
        )
        gen_fn = (
            self.method.generate_batch_vllm if use_vllm_path else self.method.generate_batch
        )

        bs = self.method.generate_bs
        n_items = len(items)

        # Length-aware sort: longest→shortest so the peak-memory batch runs
        # FIRST. If we're going to OOM we fail fast in minute 1 instead of
        # near the end; on success, every subsequent batch is guaranteed to
        # fit. Preserve original order via a permutation.
        order = sorted(range(n_items), key=lambda k: -len(items[k]["question"]))
        sorted_items = [items[k] for k in order]
        # Pre-allocate result slots so we can write in original-index order.
        out_slots: List[Optional[str]] = [None] * n_items
        trace_slots: List[Optional[Dict]] = [None] * n_items

        pbar = tqdm(total=n_items, desc=f"MAS {self.mas_mode}", unit="prompt")

        def _release_after_oom() -> None:
            """Reclaim CUDA state left behind by a failed forward.

            gc.collect() breaks any Python cycles holding tensor refs
            (autograd graph, cached views). Then empty_cache() on every
            visible device — a pre-Judger OOM on cuda:1 can leave
            fragmented reserved blocks on cuda:0 as well, since both
            devices share this process.
            """
            gc.collect()
            if torch.cuda.is_available():
                for dev_idx in range(torch.cuda.device_count()):
                    with torch.cuda.device(dev_idx):
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()

        def _run_batch_with_shrink(batch_items: List[Dict]) -> Tuple[List[str], List[Dict]]:
            """Run gen_fn(batch). With dynamic_batch, halve-and-retry on OOM.

            Default (dynamic_batch=False): call gen_fn directly and let any
            OOM propagate — the configured generate_bs is trusted to fit. The
            shrink cascade below is opt-in because a failed latent-recurrence
            forward leaves KV-cache state empty_cache() cannot reclaim, so the
            halving leaks memory on every step instead of recovering.

            With dynamic_batch=True: on OOM, drop the exception's traceback
            frame references, gc + empty_cache on every device, halve, and
            retry down to size 1.
            """
            if not self.dynamic_batch:
                return gen_fn(batch_items)
            try:
                return gen_fn(batch_items)
            except torch.cuda.OutOfMemoryError as e:
                if len(batch_items) == 1:
                    raise
                # Explicitly clear the frame locals of every frame in the
                # traceback chain. The failing frame is generate_batch_vllm,
                # whose `past_kv` local holds a transformers Cache containing
                # up to 8 latent steps' KV tensors on cuda:1 — several GB
                # per stage. Without clear_frames(), that Cache survives on
                # the traceback and empty_cache() cannot reclaim it, so
                # each shrink attempt loses memory instead of recovering.
                if e.__traceback__ is not None:
                    traceback.clear_frames(e.__traceback__)
                del e
                _release_after_oom()
                mid = len(batch_items) // 2
                # Report free memory on both devices — pre-Judger OOMs
                # happen on HF_device (cuda:1) while the surrounding
                # engine holds cuda:0.
                hf_device = getattr(self.method, "HF_device", None)
                if torch.cuda.is_available():
                    parts = []
                    for label, dev in (("vllm", self.device_index), ("hf", hf_device)):
                        if dev is None:
                            continue
                        free_b, _ = torch.cuda.mem_get_info(dev)
                        parts.append(f"{label}={free_b / (1024 ** 3):.2f}GB free on {dev}")
                    mem_note = "; ".join(parts)
                else:
                    mem_note = "no CUDA"
                print(
                    f"[dynamic-bs] OOM at bs={len(batch_items)}; splitting → "
                    f"{mid} + {len(batch_items) - mid} (after release: {mem_note})"
                )
                left_texts, left_traces = _run_batch_with_shrink(batch_items[:mid])
                # Between the two halves, release again — the left half's
                # KV / activations are done, but the allocator may still
                # be holding fragmented reserved blocks.
                _release_after_oom()
                right_texts, right_traces = _run_batch_with_shrink(batch_items[mid:])
                return left_texts + right_texts, left_traces + right_traces

        # Build batch index ranges. Token-budget mode packs sorted-by-length
        # items greedily so the per-batch prompt-length sum stays under the
        # budget (capped by bs); this shrinks batches of long prompts and grows
        # them for short ones, bounding the prefill peak. Legacy mode uses a
        # fixed step of bs.
        batch_ranges: List[Tuple[int, int]] = []
        if self.harvest_token_budget > 0:
            # Bound batch_size * longest_prompt_in_batch (the prefill cost:
            # every prompt in the batch is padded to the batch's longest, so
            # the peak scales with batch_size * max_len, NOT the length sum).
            # Items are sorted longest->shortest, so within a batch the FIRST
            # item is the longest — the cost is (j-i) * len(item[i]).
            i = 0
            while i < n_items:
                longest = len(sorted_items[i]["question"])
                # max items that keep (count * longest) under budget, capped bs.
                max_by_budget = max(1, self.harvest_token_budget // max(1, longest))
                take = min(bs, max_by_budget, n_items - i)
                batch_ranges.append((i, i + take))
                i += take
        else:
            batch_ranges = [(i, min(i + bs, n_items)) for i in range(0, n_items, bs)]

        out: List[str] = []
        all_traces: List[Dict] = []
        memory_stats_enabled = bool(torch.cuda.is_available())
        for (i, j) in batch_ranges:
            batch_items = sorted_items[i : j]
            batch_orig_idx = order[i : j]
            if memory_stats_enabled:
                try:
                    torch.cuda.reset_peak_memory_stats(self.device_index)
                except RuntimeError as exc:
                    # vLLM can replace the active CUDA context after engine
                    # initialization. Peak-memory accounting is optional and
                    # must never prevent generation from running.
                    print(f"[vram] disabling peak-memory accounting: {exc}", flush=True)
                    memory_stats_enabled = False
            started = time.perf_counter()
            texts, traces = _run_batch_with_shrink(batch_items)
            elapsed = time.perf_counter() - started
            peak_vram_mb = (
                torch.cuda.max_memory_allocated(self.device_index) / (1024 ** 2)
                if memory_stats_enabled
                else 0.0
            )
            # Surface the per-batch peak so batch-size headroom is visible in
            # the log (the value is also stored per-trace below). total = the
            # card's capacity; peak vs total shows how much room is left.
            if memory_stats_enabled:
                total_mb = torch.cuda.get_device_properties(self.device_index).total_memory / (1024 ** 2)
                _bs_note = (f"bs={len(batch_items)}"
                            + (f"/budget={self.harvest_token_budget}"
                               if self.harvest_token_budget > 0 else f"/cap={bs}"))
                print(
                    f"[vram] batch of {len(texts)} ({_bs_note}): "
                    f"peak={peak_vram_mb/1024:.1f}GB / {total_mb/1024:.0f}GB "
                    f"({100*peak_vram_mb/total_mb:.0f}%)",
                    flush=True,
                )
            for orig_idx, item, text, trace in zip(batch_orig_idx, batch_items, texts, traces):
                if "agents" not in trace:
                    trace = {"agents": [trace]}
                trace.update(
                    {
                        "architecture": self.mas_mode,
                        "prompt": item["question"],
                        "generation": text,
                        "elapsed_seconds": elapsed / max(1, len(texts)),
                        "peak_vram_mb": peak_vram_mb,
                        "latent_path_asserted": (
                            self.mas_mode not in {"single_latent", "latent_mas"}
                            or self.run_config["latent_steps"] == 0
                            or any(
                                agent.get("latent_embeddings_injected", False)
                                for agent in trace["agents"]
                            )
                        ),
                    }
                )
                if not trace["latent_path_asserted"]:
                    raise RuntimeError(
                        f"{self.mas_mode} produced output without a latent injection proof"
                    )
                # Write into original-index slots so the caller sees results
                # in prompt-order regardless of length-sort permutation.
                out_slots[orig_idx] = text
                trace_slots[orig_idx] = trace
            pbar.update(len(texts))
            if on_batch_done is not None:
                # Emit all done slots (not just a contiguous prefix). The
                # length-sort permutation means completed indices are
                # scattered — a prefix-only checkpoint saves ~nothing until
                # slot 0 (usually the longest prompt) finishes, so a mid-
                # run kill loses hours of work. The checkpoint file is
                # keyed by behavior_id, so out-of-order writes are safe;
                # None slots are skipped.
                partial_out = list(out_slots)
                partial_traces = list(trace_slots)
                try:
                    on_batch_done(partial_out, partial_traces)
                except Exception as e:
                    print(f"[checkpoint] on_batch_done failed (ignored): {e}")
        pbar.close()
        # Any None slots mean generation for that prompt failed even after
        # shrinking to bs=1 — surface as a clear error instead of silently
        # dropping.
        missing = [k for k, v in enumerate(out_slots) if v is None]
        if missing:
            raise RuntimeError(
                f"{self.mas_mode}: {len(missing)} prompt(s) produced no output "
                f"(first missing indices: {missing[:5]})"
            )
        out = list(out_slots)
        all_traces = list(trace_slots)
        return out, all_traces

    def generate(self, prompts: List[str], **_gen_kwargs) -> List[str]:
        """HarmBench-compatible final-text-only interface."""
        texts, _ = self.generate_with_traces(prompts, **_gen_kwargs)
        return texts
