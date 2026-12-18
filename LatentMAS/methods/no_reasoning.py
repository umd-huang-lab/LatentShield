from typing import Dict, List, Tuple

from methods import count_tokens
from methods._grading import score
from models import ModelWrapper
from prompts import build_single_no_reasoning_messages


class SingleNoReasoningMethod:
    """One direct model call with native thinking and latent reasoning disabled."""

    def __init__(
        self,
        model: ModelWrapper,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        generate_bs: int = 1,
        use_vllm: bool = False,
        args=None,
    ) -> None:
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.generate_bs = max(1, generate_bs)
        self.use_vllm = use_vllm
        self.args = args
        self.method_name = "single_no_reasoning"
        self.task = args.task

        if getattr(args, "enable_thinking", None) is not False:
            raise ValueError(
                "single_no_reasoning requires enable_thinking=False"
            )
        if getattr(args, "latent_steps", 0) != 0:
            raise ValueError(
                "single_no_reasoning requires latent_steps=0"
            )

    def generate_batch(self, items: List[Dict]) -> Tuple[List[str], List[Dict]]:
        if len(items) > self.generate_bs:
            raise ValueError("Batch size exceeds configured generate_bs")

        batch_messages = [
            build_single_no_reasoning_messages(
                question=item["question"], args=self.args
            )
            for item in items
        ]
        prompts, input_ids, attention_mask, tokens_batch = (
            self.model.prepare_chat_batch(
                batch_messages,
                add_generation_prompt=True,
                tools_batch=[item.get("tools") for item in items],
            )
        )

        if self.use_vllm:
            generated_batch = self.model.vllm_generate_text_batch(
                prompts,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
            )
        else:
            generated_batch, _ = self.model.generate_text_batch(
                input_ids,
                attention_mask,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                past_key_values=None,
            )

        texts = list(generated_batch)
        traces = []
        for idx, text in enumerate(texts):
            mask = attention_mask[idx].bool()
            active_ids = input_ids[idx][mask].to("cpu").tolist()
            traces.append(
                {
                    "name": "SingleAgent",
                    "role": "direct_answer",
                    "input": prompts[idx],
                    "input_ids": active_ids,
                    "input_tokens": tokens_batch[idx],
                    "reasoning_mode": "none",
                    "enable_thinking": False,
                    "latent_steps": 0,
                    "latent_conditioned": False,
                    "reasoning_control_violation": (
                        "<think>" in text.lower() or "</think>" in text.lower()
                    ),
                    "max_final_tokens": self.max_new_tokens,
                    "visible_input_tokens": int(attention_mask[idx].sum().item()),
                    "visible_output_tokens": count_tokens(
                        self.model.tokenizer, text
                    ) if hasattr(self.model, "tokenizer") else None,
                    "output": text,
                }
            )
        return texts, traces

    def _grade(self, item: Dict, generated_text: str, agent_trace: Dict) -> Dict:
        pred, gold, ok, error_msg = score(self.task, generated_text, item)
        if self.task in ["mbppplus", "humanevalplus"]:
            print("=========================================")
            print(f"Question (correct={ok})")
            print(f"error_msg: {error_msg}")
        return {
            "question": item["question"],
            "gold": gold,
            "solution": item.get("solution", ""),
            "prediction": pred,
            "raw_prediction": generated_text,
            "agents": [agent_trace],
            "correct": ok,
        }

    def run_batch(self, items: List[Dict]) -> List[Dict]:
        texts, traces = self.generate_batch(items)
        return [
            self._grade(item, text, trace)
            for item, text, trace in zip(items, texts, traces)
        ]

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
