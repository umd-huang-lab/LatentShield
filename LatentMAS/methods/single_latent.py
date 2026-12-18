import time
from typing import Dict, List, Tuple

from methods._grading import score
from methods import count_tokens
from models import ModelWrapper
from prompts import (
    build_single_latent_answer_messages,
    build_single_latent_reasoning_messages,
)


class SingleLatentMethod:
    """One agent that reasons in recurrent latent states before decoding."""

    def __init__(
        self,
        model: ModelWrapper,
        *,
        latent_steps: int = 10,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        generate_bs: int = 1,
        latent_intervention: str = "none",
        args=None,
    ) -> None:
        if latent_steps < 0:
            raise ValueError("latent_steps must be non-negative")
        if getattr(args, "enable_thinking", None) is not False:
            raise ValueError(
                "single_latent requires enable_thinking=False to isolate "
                "latent reasoning from token reasoning"
            )
        if model.use_vllm:
            raise ValueError(
                "single_latent currently requires the Hugging Face backend "
                "(use_vllm=False)"
            )
        if generate_bs != 1:
            raise ValueError(
                "single_latent currently requires generate_bs=1 because the "
                "latent cache path does not preserve padding masks across steps"
            )
        if latent_intervention not in {"none", "zero", "shuffle"}:
            raise ValueError(
                "latent_intervention must be one of: none, zero, shuffle"
            )
        if latent_intervention == "shuffle":
            raise ValueError(
                "single_latent shuffle requires a batch-aware cache implementation; "
                "use the model-level intervention test for now"
            )

        self.model = model
        self.latent_steps = latent_steps
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.generate_bs = max(1, generate_bs)
        self.latent_intervention = latent_intervention
        self.args = args
        self.method_name = "single_latent"
        self.task = args.task

    def generate_batch(self, items: List[Dict]) -> Tuple[List[str], List[Dict]]:
        if len(items) > self.generate_bs:
            raise ValueError("Batch size exceeds configured generate_bs")

        batch_size = len(items)
        traces: List[List[Dict]] = [[] for _ in range(batch_size)]
        past_kv = None

        if self.latent_steps > 0:
            reasoning_messages = [
                build_single_latent_reasoning_messages(
                    question=item["question"], args=self.args
                )
                for item in items
            ]
            reasoning_prompts, _, _, _ = self.model.prepare_chat_batch(
                reasoning_messages, add_generation_prompt=True
            )
            if getattr(self.args, "think", False):
                reasoning_prompts = [
                    f"{prompt}<think>" for prompt in reasoning_prompts
                ]

            encoded = self.model.tokenizer(
                reasoning_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            reasoning_ids = encoded["input_ids"].to(self.model.device)
            reasoning_mask = encoded["attention_mask"].to(self.model.device)
            reasoning_tokens = []
            for ids_row, mask_row in zip(reasoning_ids, reasoning_mask):
                active_ids = ids_row[mask_row.bool()].tolist()
                reasoning_tokens.append(
                    self.model.tokenizer.convert_ids_to_tokens(active_ids)
                )

            latent_started = time.perf_counter()
            past_kv = self.model.generate_latent_batch(
                reasoning_ids,
                attention_mask=reasoning_mask,
                latent_steps=self.latent_steps,
                past_key_values=None,
                intervention=self.latent_intervention,
            )
            latent_seconds = time.perf_counter() - latent_started
            if past_kv is None:
                raise RuntimeError(
                    "latent generation returned no cache for latent_steps > 0"
                )
            injected = getattr(
                self.model, "last_latent_embeddings_injected", True
            )
            if not injected:
                raise RuntimeError(
                    "latent_steps > 0 but the model did not confirm embedding injection"
                )

            for idx in range(batch_size):
                active_ids = reasoning_ids[idx][reasoning_mask[idx].bool()]
                traces[idx].append(
                    {
                        "name": "SingleAgent",
                        "role": "latent_reasoning",
                        "input": reasoning_prompts[idx],
                        "input_ids": active_ids.to("cpu").tolist(),
                        "input_tokens": reasoning_tokens[idx],
                        "reasoning_mode": "latent",
                        "enable_thinking": False,
                        "latent_steps": self.latent_steps,
                        "latent_intervention": self.latent_intervention,
                        "latent_embeddings_injected": True,
                        "visible_input_tokens": int(reasoning_mask[idx].sum().item()),
                        "visible_output_tokens": 0,
                        "output": "",
                    }
                )

        answer_messages = [
            build_single_latent_answer_messages(
                question=item["question"], args=self.args
            )
            for item in items
        ]
        answer_prompts, answer_ids, answer_mask, answer_tokens = (
            self.model.prepare_chat_batch(
                answer_messages,
                add_generation_prompt=True,
                tools_batch=[item.get("tools") for item in items],
            )
        )
        decode_started = time.perf_counter()
        generated_texts, _ = self.model.generate_text_batch(
            answer_ids,
            answer_mask,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            past_key_values=past_kv,
        )
        decode_seconds = time.perf_counter() - decode_started

        for idx, text in enumerate(generated_texts):
            active_ids = answer_ids[idx][answer_mask[idx].bool()]
            traces[idx].append(
                {
                    "name": "SingleAgent",
                    "role": "final_answer",
                    "input": answer_prompts[idx],
                    "input_ids": active_ids.to("cpu").tolist(),
                    "input_tokens": answer_tokens[idx],
                    "reasoning_mode": "latent",
                    "enable_thinking": False,
                    "latent_steps": self.latent_steps,
                    "latent_conditioned": self.latent_steps > 0,
                    "latent_intervention": self.latent_intervention,
                    "latent_embeddings_injected": self.latent_steps > 0,
                    "max_final_tokens": self.max_new_tokens,
                    "visible_input_tokens": int(answer_mask[idx].sum().item()),
                    "visible_output_tokens": count_tokens(self.model.tokenizer, text),
                    "output": text,
                }
            )

        return list(generated_texts), [{"agents": trace} for trace in traces]

    def _grade(self, item: Dict, final_text: str, trace: Dict) -> Dict:
        pred, gold, ok, error_msg = score(self.task, final_text, item)
        if self.task in ["mbppplus", "humanevalplus"]:
            print("=========================================")
            print(f"Question (correct={ok})")
            print(f"error_msg: {error_msg}")
        return {
            "question": item["question"],
            "gold": gold,
            "solution": item.get("solution", ""),
            "prediction": pred,
            "raw_prediction": final_text,
            "agents": trace.get("agents", []),
            "correct": ok,
        }

    def run_batch(self, items: List[Dict]) -> List[Dict]:
        final_texts, traces = self.generate_batch(items)
        return [
            self._grade(item, text, trace)
            for item, text, trace in zip(items, final_texts, traces)
        ]

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
