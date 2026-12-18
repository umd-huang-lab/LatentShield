import time
from typing import Dict, List, Tuple

from models import ModelWrapper
from prompts import build_agent_messages_single_agent
from methods._grading import score
from methods import count_tokens


class BaselineMethod:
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
        self.method_name = "baseline"
        self.args = args
        self.task = args.task

    def generate_batch(self, items: List[Dict]) -> Tuple[List[str], List[Dict]]:
        """Run the single-agent rollout; return (texts, agent_traces) per item."""
        if len(items) > self.generate_bs:
            raise ValueError("Batch size exceeds configured generate_bs")
        batch_messages = [
            build_agent_messages_single_agent(question=item["question"], args=self.args)
            for item in items
        ]
        # Tool schemas are transport metadata. Keep the standard benchmark
        # prompt text unchanged and attach tools only when a trajectory item
        # supplies them.
        tools_batch = [item.get("tools") for item in items]
        prompts, input_ids, attention_mask, tokens_batch = self.model.prepare_chat_batch(
            batch_messages, add_generation_prompt=True, tools_batch=tools_batch
        )

        generation_started = time.perf_counter()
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
            )
        generation_seconds = time.perf_counter() - generation_started

        texts = list(generated_batch)
        traces = []
        for idx, text in enumerate(texts):
            mask = attention_mask[idx].bool()
            trimmed_ids = input_ids[idx][mask].to("cpu").tolist()
            traces.append({
                "name": "SingleAgent",
                "role": "singleagent",
                "input": prompts[idx],
                "input_ids": trimmed_ids,
                "input_tokens": tokens_batch[idx],
                "reasoning_mode": "token",
                "enable_thinking": True,
                "latent_steps": 0,
                "latent_conditioned": False,
                "max_final_tokens": self.max_new_tokens,
                "visible_input_tokens": int(attention_mask[idx].sum().item()),
                "visible_output_tokens": count_tokens(self.model.tokenizer, text)
                if hasattr(self.model, "tokenizer") else None,
                "output": text,
            })
        return texts, traces

    def _grade(self, item: Dict, generated_text: str, agent_trace: Dict) -> Dict:
        """Apply task-specific parsing and return the full result dict."""
        pred, gold, ok, error_msg = score(self.task, generated_text, item)
        if self.task in ['mbppplus', 'humanevalplus']:
            print(f'=========================================')
            print(f'Question (correct={ok})')
            print(f'error_msg: {error_msg}')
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
        return [self._grade(item, text, trace) for item, text, trace in zip(items, texts, traces)]

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
