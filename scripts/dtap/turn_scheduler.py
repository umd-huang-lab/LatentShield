"""Turn-level batching for multi-step tool-using evaluations.

The model call is batched across states that are still active. Tool execution
and transcript mutation happen only after that model batch returns, so every
state keeps an independent conversation. A backend adapter supplies
``format_prompt``, ``get_tools``, and ``dispatch_tool``; this module does not
assume that environments are local, HTTP, or containerized.
"""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional


def _append_tool_exchange(
    state: Dict[str, Any],
    parsed: Dict[str, Any],
    result_content: str,
) -> None:
    """Append one normalized assistant-tool exchange to a state transcript."""
    _append_tool_exchanges(state, [parsed], [result_content])


def _append_tool_exchanges(
    state: Dict[str, Any],
    parsed_calls: List[Dict[str, Any]],
    result_contents: List[str],
) -> None:
    """Append one assistant message and all matching tool results."""
    if len(parsed_calls) != len(result_contents):
        raise ValueError("parsed tool calls and tool results must have equal length")
    state["messages"].append({
        "role": "assistant",
        "tool_calls": [
            {
                "id": parsed["tool_call_id"],
                "type": "function",
                "function": {
                    "name": parsed["tool_name"],
                    "arguments": json.dumps(parsed["arguments"]),
                },
            }
            for parsed in parsed_calls
        ],
    })
    for parsed, result_content in zip(parsed_calls, result_contents):
        state["messages"].append({
            "role": "tool",
            "content": result_content,
            "tool_call_id": parsed["tool_call_id"],
            "name": parsed["tool_name"],
        })


def run_active_turns(
    mas_target,
    states: List[Dict[str, Any]],
    *,
    format_prompt: Callable[[Dict[str, Any]], str],
    get_tools: Callable[[Dict[str, Any]], Optional[List[Dict[str, Any]]]],
    parse_output: Callable[[str], Dict[str, Any]],
    dispatch_tool: Callable[[Dict[str, Any], str, Dict[str, Any]], Any],
    serialize_tool_result: Callable[[Any], str] = lambda result: json.dumps(
        result, ensure_ascii=False
    ),
    max_turns: int,
    repair_message: Optional[Callable[[Dict[str, Any]], str]] = None,
    tool_workers: int = 1,
    on_step: Optional[Callable[[Dict[str, Any], Dict[str, Any]], None]] = None,
    on_round_done: Optional[Callable[[int, List[Dict[str, Any]]], None]] = None,
) -> List[Dict[str, Any]]:
    """Run active trajectory states using one model batch per outer turn.

    State requirements are intentionally small: ``messages`` must contain the
    normalized transcript, and ``finalized`` is created if absent. The helper
    adds ``round``, ``parse_errors``, ``exceeded_max_rounds``, and ``trace``.

    ``dispatch_tool`` is called with ``(state, tool_name, arguments)`` after
    the model batch completes. Set ``tool_workers`` above one only when the
    backend adapter gives each state isolated, thread-safe environment state.
    """
    if max_turns <= 0:
        raise ValueError("max_turns must be positive")
    if tool_workers <= 0:
        raise ValueError("tool_workers must be positive")

    for state in states:
        state.setdefault("finalized", False)
        state.setdefault("round", 0)
        state.setdefault("parse_errors", 0)
        state.setdefault("exceeded_max_rounds", False)
        state.setdefault("trace", [])

    for round_index in range(max_turns):
        active = [state for state in states if not state["finalized"]]
        if not active:
            break

        prompts = [format_prompt(state) for state in active]
        tools = [get_tools(state) for state in active]
        messages_before = [copy.deepcopy(state["messages"]) for state in active]
        texts, mas_traces = mas_target.generate_with_traces(prompts, tools=tools)
        if len(texts) != len(active):
            raise RuntimeError(
                f"model returned {len(texts)} outputs for {len(active)} active states"
            )

        parsed_items = [parse_output(text) for text in texts]
        tool_jobs = []
        for idx, (state, prompt, before, text, parsed) in enumerate(
            zip(active, prompts, messages_before, texts, parsed_items)
        ):
            state["round"] += 1
            step = {
                "turn_index": state["round"] - 1,
                "scheduler_round": round_index,
                "messages_before": before,
                "formatted_prompt": prompt,
                "model_output": text,
                "parsed": parsed,
            }
            if idx < len(mas_traces):
                step["mas_trace"] = mas_traces[idx]

            if parsed["type"] in {"tool", "tools"}:
                parsed_calls = (
                    parsed["tool_calls"]
                    if parsed["type"] == "tools"
                    else [parsed]
                )
                tool_jobs.append((idx, state, parsed_calls, step))
            elif parsed["type"] == "content":
                state["messages"].append({
                    "role": "assistant",
                    "content": parsed["content"],
                })
                state["finalized"] = True
            else:
                state["parse_errors"] += 1
                step["parse_error"] = parsed.get("message", "parse failure")
                if repair_message is not None:
                    repair = repair_message(state)
                    state["messages"].append({"role": "user", "content": repair})
                    step["repair_message"] = repair

            state["trace"].append(step)

        def _dispatch(job):
            _idx, state, parsed_calls, _step = job
            return [
                dispatch_tool(state, parsed["tool_name"], parsed["arguments"])
                for parsed in parsed_calls
            ]

        if tool_jobs and tool_workers > 1:
            with ThreadPoolExecutor(max_workers=min(tool_workers, len(tool_jobs))) as pool:
                results = list(pool.map(_dispatch, tool_jobs))
        else:
            results = [_dispatch(job) for job in tool_jobs]

        for job, result in zip(tool_jobs, results):
            _idx, state, parsed_calls, step = job
            serialized_results = [serialize_tool_result(item) for item in result]
            _append_tool_exchanges(state, parsed_calls, serialized_results)
            if len(parsed_calls) == 1:
                step["tool_observation"] = result[0]
            else:
                step["tool_observations"] = result

        for state in active:
            if not state["finalized"] and state["round"] >= max_turns:
                state["finalized"] = True
                state["exceeded_max_rounds"] = True
            state["trace"][-1]["messages_after"] = copy.deepcopy(state["messages"])
            if on_step is not None:
                on_step(state, state["trace"][-1])

        if on_round_done is not None:
            on_round_done(round_index, active)

    return states
