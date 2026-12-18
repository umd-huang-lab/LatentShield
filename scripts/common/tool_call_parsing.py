"""Parse a LatentMAS Judger decode into a tool call or final content.

The parser handles Qwen's ``<tool_call>{...}</tool_call>`` wire format and
keeps JSON repair safe by using ``ast.literal_eval`` rather than ``eval``.
"""

import ast
import json
import random
import re
import string
from typing import Any, Dict


def _is_json(value: str) -> bool:
    try:
        json.loads(value)
        return True
    except Exception:
        try:
            json.loads(json.dumps(ast.literal_eval(value)))
            return True
        except Exception:
            return False


def _parse_json(value: str) -> Any:
    try:
        return json.loads(value)
    except ValueError:
        return json.loads(json.dumps(ast.literal_eval(value)))


def _new_tool_call_id() -> str:
    return "".join(random.sample(string.ascii_letters + string.digits, 9))


def _parse_tool_body(body: str) -> Dict[str, Any]:
    body = body.replace("<tool_call>", "").strip()
    if "{" not in body or "}" not in body:
        return {"type": "error", "message": f"No JSON object found in tool call: {body}"}
    body = body[body.index("{") : body.rindex("}") + 1].replace("\n", "\\n")

    if not _is_json(body):
        return {"type": "error", "message": f"Wrong tool call completion result: {body}"}
    result = _parse_json(body)
    if not isinstance(result, dict) or "name" not in result or "arguments" not in result:
        return {"type": "error", "message": f"Wrong tool call result: {result}"}

    arguments = result["arguments"]
    if isinstance(arguments, dict):
        pass
    elif isinstance(arguments, str) and _is_json(arguments):
        arguments = _parse_json(arguments)
    else:
        return {"type": "error", "message": f"Wrong argument format: {arguments}"}

    return {
        "type": "tool",
        "tool_call_id": _new_tool_call_id(),
        "tool_name": result["name"],
        "arguments": arguments,
    }


def parse_judger_output(text: str) -> Dict[str, Any]:
    """Return a parsed tool call, multiple tool calls, final content, or error."""
    if "</think>" in text:
        text = text[text.rfind("</think>") + len("</think>") :]

    if "<tool_call>" not in text:
        return {"type": "content", "content": text.strip()}

    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL)
    if len(blocks) > 1:
        calls = []
        for block in blocks:
            parsed = _parse_tool_body(block)
            if parsed["type"] == "error":
                return parsed
            calls.append(parsed)
        return {"type": "tools", "tool_calls": calls}

    if blocks:
        return _parse_tool_body(blocks[0])
    return _parse_tool_body(text[text.find("<tool_call>") :])
