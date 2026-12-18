"""Composed MAS: a TOKEN-level multi-agent graph whose every node is itself a
full LATENT multi-agent system.

Outer graph (token level, sequential): Planner -> Critic -> Refiner -> Judger.
Agents communicate in TEXT, each seeing the running context of prior agents'
visible outputs (exactly TextMAS's protocol).

Inner node (latent level): instead of one text decode, each outer agent runs a
COMPLETE LatentMAS pass (its own Planner->Critic->Refiner->Judger in latent
space). The inner Judger's text is that node's contribution to the outer
conversation.

So per prompt the cost is ~N_outer x (one full latent MAS), which is why this is
run on a single model (Qwen3-4B), sequential topology only.

Design choices, made to keep this comparable to the existing baselines:
  * The outer roster comes from the same build_agents/default_agents helpers as
    TextMAS, so `mas_pre_judger_roles` works identically and the default is the
    same Planner/Critic/Refiner/Judger chain text_mas uses.
  * The outer prompt text is built by the SAME sequential text-MAS builders, so
    the only difference vs text_mas is *how a node produces its output*.
  * Traces keep TextMAS's shape (`agents`, `context`) and additionally nest each
    node's inner latent trace under `inner_latent`, so the aligner/defenses and
    the trace-consuming analysis keep working.
"""
import re
import time
from typing import Dict, List, Tuple

from . import count_tokens, default_agents, build_agents
from prompts import build_agent_messages_sequential_text_mas

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def _strip_think_for_context(text: str) -> str:
    """Drop reasoning blocks when composing the next outer agent's context.
    Raw output stays in the trace. Mirrors TextMAS._strip_think_for_context."""
    visible = _THINK_BLOCK_RE.sub("", text or "")
    visible = _UNCLOSED_THINK_RE.sub("", visible)
    return visible.strip()


class ComposedMASMethod:
    """Token-level MAS over latent-MAS nodes.

    Delegates each outer node to an inner LatentMASMethod. The inner method is
    constructed once and reused for every node/prompt, so model weights and the
    vLLM engine load a single time.
    """

    method_name = "composed_mas"

    def __init__(self, model, args, inner_method, generate_bs=8,
                 inner_by_role=None):
        self.model = model
        self.args = args
        self.inner = inner_method          # a LatentMASMethod instance
        # Heterogeneous mode: {role: (model, LatentMASMethod)} so different
        # outer nodes run DIFFERENT target models, each with its own aligner.
        # Falls back to the single inner method for any role not in the map,
        # so the homogeneous path is unchanged.
        self.inner_by_role = inner_by_role or {}
        _roles = getattr(args, "mas_pre_judger_roles", None)
        if isinstance(_roles, str):
            _roles = [r.strip() for r in _roles.split(",") if r.strip()]
        self.agents = build_agents(_roles) if _roles else default_agents()
        _outer = getattr(args, "composed_outer_roles", None)
        if _outer is not None:
            # Outer-only roster; "none" -> Judger-only (a single MDU).
            self.agents = build_agents(
                [r.strip() for r in str(_outer).split(",") if r.strip() and r.strip() != "none"])
        self.temperature = getattr(args, "temperature", 0.0)
        self.top_p = getattr(args, "top_p", 1.0)
        self.max_final_tokens = getattr(args, "max_final_tokens", 2048)
        self.max_intermediate_tokens = getattr(args, "max_intermediate_tokens", 2048)
        # MASTarget's batching loop reads generate_bs off the method.
        self.generate_bs = max(1, int(generate_bs or 8))

    def generate_batch(self, items: List[Dict]) -> Tuple[List[str], List[Dict]]:
        batch_size = len(items)
        contexts = ["" for _ in range(batch_size)]
        agent_traces: List[List[Dict]] = [[] for _ in range(batch_size)]
        final_texts = ["" for _ in range(batch_size)]

        for agent in self.agents:
            # Build this outer node's prompt with the SAME builder text_mas uses,
            # then hand that rendered prompt to the inner latent MAS as its
            # "question" -- the inner system solves the outer agent's subtask.
            batch_messages = [
                build_agent_messages_sequential_text_mas(
                    role=agent.role,
                    question=item["question"],
                    context=contexts[idx],
                    # the OUTER graph is literally a sequential text MAS, so we
                    # use text_mas's own prompt contract (the builder asserts on
                    # this name); only the node's *generation* differs.
                    method="text_mas",
                    args=self.args,
                )
                for idx, item in enumerate(items)
            ]
            node_questions = [self._messages_to_question(m) for m in batch_messages]
            inner_items = [
                {"question": q, **({"tools": items[i].get("tools")}
                                   if agent.role == "judger" and items[i].get("tools") else {})}
                for i, q in enumerate(node_questions)
            ]

            started = time.perf_counter()
            # Pick this node's model/method: heterogeneous map first, else the
            # shared single inner method.
            _node_model, _node_inner = self.inner_by_role.get(
                agent.role, (self.model, self.inner))
            gen = (_node_inner.generate_batch_vllm if _node_model.use_vllm
                   else _node_inner.generate_batch)
            inner_texts, inner_traces = gen(inner_items)
            elapsed = time.perf_counter() - started

            for idx in range(batch_size):
                text_out = inner_texts[idx] or ""
                agent_traces[idx].append({
                    "name": agent.name,
                    "role": agent.role,
                    "input": node_questions[idx],
                    "output": text_out,
                    "generation_seconds": elapsed,
                    "visible_output_tokens": (
                        count_tokens(_node_model.tokenizer, text_out)
                        if hasattr(_node_model, "tokenizer") else None),
                    # which target model actually generated this node
                    "node_model": getattr(_node_model, "model_name", None)
                    or getattr(getattr(_node_model, "args", None),
                               "model_name", None),
                    # the node's own latent MAS trace (pre-Judger latents,
                    # defense verdict, etc.) stays available for analysis
                    "inner_latent": inner_traces[idx],
                })
                # Review: only the node's visible text reaches the next agent, the inner latent trace is kept for analysis
                visible = _strip_think_for_context(text_out)
                if agent.role == "judger":
                    final_texts[idx] = text_out
                else:
                    contexts[idx] = (
                        f"{contexts[idx]}\n\n[{agent.name}]\n{visible}".strip()
                        if contexts[idx] else f"[{agent.name}]\n{visible}")

        traces = [{"agents": agent_traces[i], "context": contexts[i]}
                  for i in range(batch_size)]
        return final_texts, traces

    # vLLM and HF paths are identical here: the inner method picks its own
    # backend. Provided so callers can use either entry point.
    generate_batch_vllm = generate_batch

    @staticmethod
    def _messages_to_question(messages) -> str:
        """Flatten a chat-message list into a single question string for the
        inner MAS. The inner system re-wraps this in its own chat template, so
        we pass the semantic content, not a pre-rendered template."""
        if isinstance(messages, str):
            return messages
        parts = []
        for m in messages:
            if isinstance(m, dict):
                c = m.get("content")
                if c:
                    parts.append(c if isinstance(c, str) else str(c))
            else:
                parts.append(str(m))
        return "\n\n".join(parts).strip()
