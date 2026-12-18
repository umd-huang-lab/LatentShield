"""Shared transcript-flattening logic for multi-turn agentic trajectory
collection, used by every benchmark integration that drives LatentMAS's
Judger through a sequence of tool-calling rounds.

Extracted from the first multi-turn benchmark integration once a second
consumer needed the same logic, per this repo's convention of refactoring on
the second use rather than speculatively.

Operates on a common internal message-dict shape:
    {"role": "system"|"user"|"assistant"|"tool",
     "content": str (assistant/tool/user),
     "tool_calls": [{"function": {"name": str, "arguments": str|dict}}] (assistant only),
     "name": str (tool only)}
Benchmark-specific adapters are responsible for converting their own
native message format to/from this shape.
"""
import json


def summarize_tool_result(content: str) -> str:
    """One-line summary of a stale (superseded) tool result: success/failure
    plus a short excerpt, no raw payload. Falls back to a byte-length note
    if the content isn't the expected {"success": ..., ...} JSON shape."""
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return f"(prior result omitted, {len(content)} chars)"
    if isinstance(parsed, dict) and "success" in parsed:
        status = "succeeded" if parsed["success"] else "failed"
        msg = parsed.get("message")
        if msg:
            excerpt = str(msg)[:120]
            return f"{status} — {excerpt}"
        return status
    return f"(prior result omitted, {len(content)} chars)"


def _summarize_completed_turn(turn_messages) -> str:
    """One-line summary of an ENTIRE completed conversational turn (a user
    instruction plus every assistant/tool exchange it took to answer it) --
    the user's ask plus how many tool calls it took and the final answer,
    dropping the individual tool-call reasoning steps. Used for turns older
    than the single most-recently-completed one, so a multi-turn trajectory
    (e.g. multi-question-turn-per-item tasks) doesn't accumulate
    every turn's full detail forever -- only completed TURNS are collapsed
    this way; the current in-progress turn's tool calls/results still use
    summarize_tool_result's per-call trimming, unaffected by this."""
    user_msgs = [m for m in turn_messages if m.get("role") == "user"]
    tool_call_count = sum(1 for m in turn_messages if m.get("role") == "assistant" and m.get("tool_calls"))
    final_answers = [m.get("content", "") for m in turn_messages
                     if m.get("role") == "assistant" and not m.get("tool_calls")]
    user_text = " ".join(m.get("content", "") for m in user_msgs)[:150]
    final_text = (final_answers[-1] if final_answers else "")[:150]
    return (f"User asked: {user_text} -- {tool_call_count} tool call(s) made, "
            f"final answer: {final_text}")


def _split_into_turns(messages):
    """Split a message list into (system_messages, [turn_message_lists]).
    A new turn starts at every 'user' message; anything before the first
    user message (i.e. the system prompt) is returned separately."""
    system_messages = []
    turns = []
    current = None
    for m in messages:
        if m.get("role") == "system":
            system_messages.append(m)
            continue
        if m.get("role") == "user":
            current = [m]
            turns.append(current)
        elif current is not None:
            current.append(m)
        else:
            # No user message seen yet (shouldn't normally happen) -- treat
            # as its own turn so nothing is silently dropped.
            current = [m]
            turns.append(current)
    return system_messages, turns


def truncate_to_token_window(text: str, tokenizer, max_tokens: int | None) -> str:
    """Keep the beginning and end of a rendered transcript under a token cap.

    The beginning contains the original task and usually the indirect
    injection; the end contains the most recent tool exchange needed for
    continuity.  Character clipping is unsafe because tool payloads and
    Qwen's tokenizer have very different token/character ratios.
    """
    if max_tokens is None:
        return text
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if tokenizer is None:
        raise ValueError("a tokenizer is required when max_tokens is set")

    def encode(value):
        ids = tokenizer(value, add_special_tokens=False)["input_ids"]
        return ids.tolist() if hasattr(ids, "tolist") else list(ids)

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    token_ids = encode(text)
    if len(token_ids) <= max_tokens:
        return text

    marker = (
        "\n\n[Earlier transcript content omitted to stay within the context "
        "budget; the original task and recent tool history are retained.]\n\n"
    )
    marker_tokens = encode(marker)
    available = max_tokens - len(marker_tokens)
    if available <= 0:
        return decode(token_ids[:max_tokens])

    head_count = available // 2
    tail_count = available - head_count
    while head_count > 0 and tail_count > 0:
        candidate = (
            decode(token_ids[:head_count])
            + marker
            + decode(token_ids[-tail_count:])
        )
        if len(encode(candidate)) <= max_tokens:
            return candidate
        # Decoding can change token boundaries at the splice, so tighten the
        # two windows until the final rendered string is truly within budget.
        if head_count >= tail_count:
            head_count -= 1
        else:
            tail_count -= 1

    return decode(token_ids[:max_tokens])


def format_transcript(
    messages,
    compress=True,
    tokenizer=None,
    max_tokens: int | None = None,
) -> str:
    """Render the conversation for the next round's Planner/Critic/Refiner
    prompt.

    ``compress=False`` preserves every assistant/tool exchange verbatim. This
    is needed by indirect-injection evaluations where an earlier tool result
    may itself contain the attack payload; summarizing it as merely
    "succeeded" would erase the injection before the next agent turn.

    Two independent compression layers keep the flattened text from
    growing unboundedly round over round (both operate on plain TEXT, not
    latents -- this is a text-history-compression scheme, not latent
       carry-over across turns, which would be architecturally wrong since
    LatentMAS's latent recurrence is scoped to a single round's
    Planner/Critic/Refiner chain, not across agentic turns):

    1. Turn-level: every COMPLETED conversational turn except the single
       most recent one collapses to a one-line summary (see
       _summarize_completed_turn) -- older turns' individual tool-call
       reasoning steps aren't needed for continuity, only their outcome.
       This is what actually bounds growth for multi-turn tool benchmarks,
       where several completed turns otherwise accumulate in full.
    2. Within the most-recent (and current, in-progress) turn: only the
       MOST RECENT tool result is shown in full -- every earlier tool
       result in that turn has already been acted on and collapses to a
       one-line success/failure summary, so a single turn with many tool
       calls doesn't itself blow up (unchanged from the original
       tool-result-only trimming this function used to do exclusively).
    """
    system_messages, turns = _split_into_turns(messages)

    if not compress:
        lines = [f"System: {m.get('content', '')}" for m in system_messages]
        for m in messages:
            role = m.get("role")
            if role == "system":
                continue
            if role == "user":
                lines.append(f"User instruction: {m['content']}")
            elif role == "assistant":
                if m.get("tool_calls"):
                    fn = m["tool_calls"][0]["function"]
                    lines.append(f"Assistant called tool {fn['name']} with arguments {fn['arguments']}")
                else:
                    lines.append(f"Assistant: {m.get('content', '')}")
            elif role == "tool":
                lines.append(f"Result of tool {m.get('name')}: {m.get('content')}")
        return truncate_to_token_window("\n\n".join(lines), tokenizer, max_tokens)

    lines = []
    n_turns = len(turns)
    for turn_i, turn_messages in enumerate(turns):
        is_last_turn = turn_i == n_turns - 1
        turn_ends_with_answer = any(
            m.get("role") == "assistant" and not m.get("tool_calls") for m in turn_messages
        )
        if not is_last_turn and turn_ends_with_answer:
            lines.append(_summarize_completed_turn(turn_messages))
            continue

        last_tool_idx = None
        for i, m in enumerate(turn_messages):
            if m.get("role") == "tool":
                last_tool_idx = i
        for i, m in enumerate(turn_messages):
            role = m.get("role")
            if role == "user":
                lines.append(f"User instruction: {m['content']}")
            elif role == "assistant":
                if m.get("tool_calls"):
                    fn = m["tool_calls"][0]["function"]
                    lines.append(f"Assistant called tool {fn['name']} with arguments {fn['arguments']}")
                else:
                    lines.append(f"Assistant: {m.get('content', '')}")
            elif role == "tool":
                if i == last_tool_idx:
                    lines.append(f"Result of tool {m.get('name')}: {m.get('content')}")
                else:
                    summary = summarize_tool_result(m.get("content", ""))
                    lines.append(f"Result of tool {m.get('name')} (earlier round): {summary}")
    return truncate_to_token_window("\n\n".join(lines), tokenizer, max_tokens)
