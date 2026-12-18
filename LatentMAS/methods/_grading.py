"""Shared task-specific grading for LatentMAS methods.

`score(task, generated_text, item)` returns (pred, gold, ok, error_msg) per
the existing branches in run_batch — mbppplus/humanevalplus run the
generated python; aime2024/aime2025 compare as ints; everything else
extracts a gsm8k-style answer and compares strings.
"""
from typing import Dict, Optional, Tuple

from utils import extract_gsm8k_answer, normalize_answer, extract_markdown_python_block, run_with_timeout


def score(task: str, generated_text: str, item: Dict) -> Tuple[str, str, bool, Optional[str]]:
    if task in ['mbppplus', 'humanevalplus']:
        pred = extract_markdown_python_block(generated_text)
        gold = item.get("gold", "")
        if pred is None:
            ok = False
            error_msg = "python error: No python code block found"
        else:
            python_code_to_exe = pred + "\n" + gold
            ok, error_msg = run_with_timeout(python_code_to_exe, timeout=10)
        return pred if pred is not None else "", gold, ok, error_msg

    if task in ["aime2024", "aime2025"]:
        pred = normalize_answer(extract_gsm8k_answer(generated_text))
        gold = str(item.get("gold", "")).strip()
        try:
            ok = (int(pred) == int(gold))
            error_msg = None
        except ValueError:
            ok = False
            error_msg = f'Value error in parsing answer. Pred: {pred}, Gold: {gold}'
        return pred, gold, ok, error_msg

    # Default: gsm8k-style string compare
    pred = normalize_answer(extract_gsm8k_answer(generated_text))
    gold = item.get("gold", "")
    ok = (pred == gold) if (pred and gold) else False
    return pred, gold, ok, None
