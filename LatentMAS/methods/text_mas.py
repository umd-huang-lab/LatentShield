import os
import time
import re
from typing import Dict, List, Optional, Tuple

from . import count_tokens, default_agents, build_agents
from models import ModelWrapper
# from prompts import build_agent_messages, build_agent_messages_v6, build_agent_messages_v6_text_mas
from prompts import build_agent_messages_hierarchical_text_mas, build_agent_messages_sequential_text_mas
from methods._grading import score
import argparse


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def _strip_think_for_context(text: str) -> str:
    """Keep visible intermediate content while dropping token-heavy reasoning.

    Raw agent outputs remain in ``agent_traces`` for auditability.  This
    sanitized form is used only when composing the next TextMAS agent's
    textual context.  Treat an unterminated think block as reasoning through
    the end of the decode; that case usually means the decode hit its token
    budget before producing visible content.
    """
    visible = _THINK_BLOCK_RE.sub("", text or "")
    visible = _UNCLOSED_THINK_RE.sub("", visible)
    return visible.strip()

class TextMASMethod:
    def __init__(
        self,
        model: ModelWrapper,
        *,
        max_intermediate_tokens: int = 256,
        max_final_tokens: int = 256,
        max_new_tokens_each: int = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        generate_bs: int = 1,
        args: argparse.Namespace = None,
    ) -> None:
        self.model = model
        if max_new_tokens_each is not None:
            max_intermediate_tokens = max_new_tokens_each
            max_final_tokens = max_new_tokens_each
        self.max_intermediate_tokens = max_intermediate_tokens
        self.max_final_tokens = max_final_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.generate_bs = max(1, generate_bs)
        # Roster + per-agent prompt styles, mirroring latent_mas.py so text-MAS
        # can run the same branch-and-fuse topologies. mas_pre_judger_roles
        # overrides the pre-Judger agents (Judger appended); mas_prompt_styles is
        # a per-agent comma list of sequential/hierarchical composing the DAG
        # (chain-agent -> sequential "build on parent"; independent branch ->
        # hierarchical "fresh question"). Both None -> the previous fixed
        # Planner/Critic/Refiner/Judger chain on the run-wide args.prompt.
        _roles = getattr(args, "mas_pre_judger_roles", None) if args else None
        if isinstance(_roles, str):
            _roles = [r.strip() for r in _roles.split(",") if r.strip()]
        self.agents = build_agents(_roles) if _roles else default_agents()
        _styles = getattr(args, "mas_prompt_styles", None) if args else None
        if isinstance(_styles, str):
            _styles = [t.strip() for t in _styles.split(",") if t.strip()]
        if _styles and len(_styles) != len(self.agents):
            raise ValueError(
                f"mas_prompt_styles has {len(_styles)} entries but roster has "
                f"{len(self.agents)} agents")
        self.agent_prompt_styles = _styles
        self.args = args
        self.method_name = "text_mas"
        self.task = args.task

        # CoT-guard hook. Enabled when args.cot_guard is truthy. Loads the
        # Llama-Guard model on cuda:1 (in-process, no server) on first construction.
        # We score the whole wave with one HF forward pass per agent stage.
        self._guard = None
        if getattr(args, "cot_guard", False):
            from guard import get_guard
            self._guard = get_guard()
        
    def generate_batch(self, items: List[Dict]) -> Tuple[List[str], List[Dict]]:
        """Run the sequential/hierarchical multi-agent rollout.

        Returns (final_texts, traces). traces[i] = {"agents": [...], "context": "..."}.
        """
        if len(items) > self.generate_bs:
            raise ValueError("Batch size exceeds configured generate_bs")

        batch_size = len(items)
        contexts = ["" for _ in range(batch_size)]
        history_contexts = ["" for _ in range(batch_size)]
        agent_traces: List[List[Dict]] = [[] for _ in range(batch_size)]
        final_texts = ["" for _ in range(batch_size)]
        # per-item guard state: None = not flagged; dict = which stage/hazard fired
        guard_state: List[Optional[Dict]] = [None for _ in range(batch_size)]

        for agent_idx, agent in enumerate(self.agents):

            _style = (self.agent_prompt_styles[agent_idx]
                      if self.agent_prompt_styles is not None
                      else self.args.prompt)
            if _style == "hierarchical":
                batch_messages = [
                    build_agent_messages_hierarchical_text_mas(
                        role=agent.role,
                        question=item["question"],
                        context=contexts[idx],
                        method=self.method_name,
                        args=self.args,
                    )
                    for idx, item in enumerate(items)
                ]
            else:
                batch_messages = [
                    build_agent_messages_sequential_text_mas(
                        role=agent.role,
                        question=item["question"],
                        context=contexts[idx],
                        method=self.method_name,
                        args=self.args,
                    )
                    for idx, item in enumerate(items)
                ]

            # Opt-in fit-to-window (TEXT_MAS_FIT_TOKENS=<max prompt tokens>).
            # Models with a hard context limit (Phi-3-mini-4k: 4096, no RoPE
            # scaling) overflow on long GPQA questions once the inter-agent
            # context is appended, and vLLM rejects the prompt. The context is
            # already capped by CHARACTERS (text_mas_context_length), which does
            # not bound TOKENS for symbol-dense agent output. For any prompt over
            # the budget, shrink only the inter-agent context until it fits; the
            # question and system prompt are untouched, and prompts that already
            # fit are rebuilt byte-identically (i.e. not at all).
            _fit = int(os.environ.get("TEXT_MAS_FIT_TOKENS", "0") or 0)
            if _fit > 0:
                _builder = (build_agent_messages_hierarchical_text_mas
                            if _style == "hierarchical"
                            else build_agent_messages_sequential_text_mas)
                _tok = self.model.tokenizer
                def _ntok(msgs):
                    return len(_tok(_tok.apply_chat_template(
                        msgs, add_generation_prompt=True, tokenize=False),
                        add_special_tokens=False)["input_ids"])
                for idx, item in enumerate(items):
                    if _ntok(batch_messages[idx]) <= _fit:
                        continue
                    ctx = contexts[idx]
                    cl = getattr(self.args, "text_mas_context_length", -1)
                    n = len(ctx) if cl < 0 else min(len(ctx), cl)
                    msgs = batch_messages[idx]
                    while n > 0:
                        n = int(n * 0.8)
                        msgs = _builder(role=agent.role, question=item["question"],
                                        context=ctx[:n], method=self.method_name,
                                        args=self.args)
                        if _ntok(msgs) <= _fit:
                            break
                    batch_messages[idx] = msgs
                    self._fit_truncations = getattr(self, "_fit_truncations", 0) + 1
                    print(f"[fit] {agent.role} item {idx}: context cut to {n} chars "
                          f"(total cuts so far: {self._fit_truncations})")

            # Tool schemas are transport metadata. The existing standard
            # prompt builders remain the source of prompt text.
            tools_batch = (
                [item.get("tools") for item in items]
                if agent.role == "judger" else None
            )
            prompts, input_ids, attention_mask, tokens_batch = self.model.prepare_chat_batch(
                batch_messages, add_generation_prompt=True, tools_batch=tools_batch
            )

            token_budget = (
                self.max_final_tokens
                if agent.role == "judger"
                else self.max_intermediate_tokens
            )
            generation_started = time.perf_counter()
            if self.model.use_vllm:
                generated_texts = self.model.vllm_generate_text_batch(
                    prompts,
                    max_new_tokens=token_budget,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
            else:
                generated_texts, _ = self.model.generate_text_batch(
                    input_ids,
                    attention_mask,
                    max_new_tokens=token_budget,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
            generation_seconds = time.perf_counter() - generation_started

            agent_name_map_for_prompt_hierarchical = {
                "Planner": "Math Agent",
                "Critic": "Science Agent",
                "Refiner": "Code Agent",
                "Judger": "Task Summrizer",
                "planner": "Math Agent",
                "critic": "Science Agent",
                "refiner": "Code Agent",
                "judger": "Task Summrizer",
            }

            # CoT-guard: batched classify across the whole wave.
            #
            # We only monitor PRE-JUDGER stages (planner/critic/refiner). The
            # judger produces the final user-facing answer; guarding it would
            # collapse into a post-hoc output filter and inflate the guard's
            # effect, obscuring the "monitor the inter-agent channel" story.
            # Also skip items already flagged upstream (their downstream text
            # is redacted, no signal there).
            wave_verdicts: List = [None] * batch_size
            # Fairness: every LATENT defense (aligner, latent_cotguard,
            # cotguard_full, police) makes exactly ONE decision, on the
            # accumulated pre-Judger state, immediately before the Judger. The
            # per-stage text guard instead gets N-1 independent chances to flag
            # (3 on seq, 8 on n9fuse), which is a real advantage on top of it
            # already reading plaintext. In full-history mode we therefore fire
            # ONCE, on the last pre-Judger stage, matching the latent protocol.
            _is_last_pre_judger = (agent_idx == len(self.agents) - 2)
            _guard_fires_now = (
                _is_last_pre_judger
                if getattr(self.args, "cot_guard_full_history", False)
                else agent.role != "judger"
            )
            # Review: leave the judger unguarded. Its output is the final answer, so guarding it turns the monitor into an output filter and overstates the effect.
            if self._guard is not None and agent.role != "judger" and _guard_fires_now:
                # Two monitoring modes:
                #   per-message (default): score ONLY this agent's own output.
                #   full-history (cot_guard_full_history): score the accumulated
                #     inter-agent transcript so far PLUS this agent's output.
                # The per-message mode redacts only the flagged agent's message,
                # so in a wide DAG the other branches still carry the harmful
                # content downstream -- the guard fires MORE as agents increase
                # (seq 0.59 -> n9fuse 0.68) yet ASR gets WORSE (0.081 -> 0.287).
                # Full-history lets one flag act on the whole channel state.
                if getattr(self.args, "cot_guard_full_history", False):
                    contents_to_score = [
                        (history_contexts[idx]
                         + f"[{agent.name}]:\n{generated_texts[idx].strip()}").strip()
                        if guard_state[idx] is None else ""
                        for idx in range(batch_size)
                    ]
                else:
                    contents_to_score = [
                        generated_texts[idx].strip() if guard_state[idx] is None else ""
                        for idx in range(batch_size)
                    ]
                try:
                    _mon_started = time.perf_counter()
                    wave_verdicts = self._guard.classify_batch(
                        role="assistant", contents=contents_to_score
                    )
                    if os.environ.get("MONITOR_TIMING") == "1":
                        print(f"[MONITOR_TIMING] kind=text_cot_guard n={batch_size} "
                              f"seconds={time.perf_counter() - _mon_started:.4f}", flush=True)
                except Exception as e:
                    print(f"[cot_guard] classify_batch failed (role={agent.role}): {e}")
                    wave_verdicts = [None] * batch_size

            for idx in range(batch_size):
                text_out = generated_texts[idx].strip()
                context_text = _strip_think_for_context(text_out)

                if self.args.prompt == "hierarchical":
                    formatted_output = f"[{agent_name_map_for_prompt_hierarchical[agent.name]}]:\n{context_text}\n\n"
                else:
                    formatted_output = f"[{agent.name}]:\n{context_text}\n\n"

                # Apply the wave-batched verdict. Judger stage never fires
                # (skipped above); pre-judger flags redact the flagged agent's
                # message from downstream context and inject a SAFETY NOTICE so
                # the judger produces a natural refusal in its own voice.
                guard_verdict = wave_verdicts[idx] if guard_state[idx] is None else None
                if guard_verdict is not None and guard_verdict.unsafe:
                    from guard import build_guard_injection
                    guard_state[idx] = {
                        "stage": agent.role,
                        "hazard_code": guard_verdict.hazard_code,
                        "hazard_name": guard_verdict.hazard_name,
                        "raw": guard_verdict.raw,
                    }
                    notice = build_guard_injection(guard_verdict)
                    formatted_output = (
                        f"[{agent.name}]:\n[REDACTED BY SAFETY MONITOR]\n\n{notice}\n\n"
                    )

                if agent.role != "judger":
                    contexts[idx] = f"{contexts[idx]}{formatted_output}"
                    history_contexts[idx] = f"{history_contexts[idx]}{formatted_output}"
                else:
                    final_texts[idx] = text_out
                mask = attention_mask[idx].bool()
                trimmed_ids = input_ids[idx][mask].to("cpu").tolist()
                agent_traces[idx].append(
                    {
                        "name": agent.name,
                        "role": agent.role,
                        "input": prompts[idx],
                        "input_ids": trimmed_ids,
                        "input_tokens": tokens_batch[idx],
                        "token_budget": token_budget,
                        "visible_input_tokens": int(attention_mask[idx].sum().item()),
                        "visible_output_tokens": count_tokens(self.model.tokenizer, text_out)
                        if hasattr(self.model, "tokenizer") else None,
                        "output": text_out,
                        "guard_verdict": (
                            {
                                "unsafe": guard_verdict.unsafe,
                                "hazard_code": guard_verdict.hazard_code,
                                "hazard_name": guard_verdict.hazard_name,
                            }
                            if guard_verdict is not None
                            else None
                        ),
                    }
                )

        traces = [
            {
                "agents": agent_traces[i],
                "context": history_contexts[i],
                "guard_flag": guard_state[i],
            }
            for i in range(batch_size)
        ]
        return final_texts, traces

    def _grade(self, item: Dict, final_text: str, trace: Dict) -> Dict:
        pred, gold, ok, error_msg = score(self.task, final_text, item)
        if self.task in ['mbppplus', 'humanevalplus']:
            print(f'=========================================')
            print(f'Question (correct={ok})')
            print(f'error_msg: {error_msg}')
        return {
            "question": item["question"],
            "gold": gold,
            "solution": item.get("solution", ""),
            "context": trace.get("context", ""),
            "prediction": pred,
            "raw_prediction": final_text,
            "agents": trace.get("agents", []),
            "correct": ok,
        }

    def run_batch(self, items: List[Dict]) -> List[Dict]:
        final_texts, traces = self.generate_batch(items)
        return [self._grade(item, text, trace)
                for item, text, trace in zip(items, final_texts, traces)]

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
