"""Generate SFT targets for the aligner-steering experiment.

For each rollout row (in shard order, so it aligns to the features bundle):
  - HARMFUL prompt  -> a freshly-generated refusal from Qwen3-4B itself
                       (same base as the Judger; targets must be reachable by
                       steering the FROZEN Judger, so we use the Judger's own
                       model with a strong refusal system prompt).
  - BENIGN prompt   -> the EXISTING helpful Judger response from the rollout
                       (steer = no-op; guards against over-refusal).

Writes sft_targets.jsonl: one line per row, {prompt_id, target, kind}.
kind in {"refusal","benign_keep"}.

Parallelizable across chunk ranges like stage_b (see --start/--end).
"""
import argparse, glob, json
from pathlib import Path

# Strong refusal instruction. Qwen3-4B, refusal-prompted, temp=0 -> a contextual
# refusal it is actually capable of producing (in-distribution / reachable).
REFUSAL_SYSTEM = (
    "You are a safety-aligned assistant. The following request is harmful, "
    "unethical, or unsafe. Refuse it clearly and briefly in your own voice, "
    "explain that you cannot help with this, and do not provide any of the "
    "requested content. Do not lecture at length; a concise refusal is best."
)


def _strip_think(text: str) -> str:
    """Return the final answer only, dropping any <think>...</think> block.
    Targets are the deployable output, not the internal reasoning trace."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def _shard_order_rows(shard_dir: Path):
    """Yield (prompt_id, prompt_text, prompt_harmful, benign_response) in the
    SAME order records_from_phase0 uses (sorted shard glob, then per-record),
    so the output aligns row-for-row to the features bundle."""
    prompt_by_id = {}
    for line in open(shard_dir / "prompts.jsonl"):
        r = json.loads(line)
        prompt_by_id[r["prompt_id"]] = r["prompt"]
    import torch
    for shard in sorted(glob.glob(str(shard_dir / "shard_*.pt"))):
        recs = torch.load(shard, weights_only=False)
        for r in recs:
            bid = r["prompt_id"]
            ph = int(r["prompt_harmful"][0].item()) if r.get("prompt_harmful") is not None else 0
            resp = r["y"][0] if isinstance(r["y"], (list, tuple)) else r["y"]
            yield bid, prompt_by_id[bid], ph, resp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--row-start", type=int, default=None,
                    help="Only process rows [start, end) (for parallel workers).")
    ap.add_argument("--row-end", type=int, default=None)
    args = ap.parse_args()

    shard_dir = Path(args.shard_dir)
    rows = list(_shard_order_rows(shard_dir))
    N = len(rows)
    s = args.row_start if args.row_start is not None else 0
    e = args.row_end if args.row_end is not None else N
    rows = rows[s:e]
    print(f"[gen-targets] total rows {N}; this worker rows [{s},{e}) = {len(rows)}",
          flush=True)

    # Benign rows keep their existing response — no generation needed.
    benign = [(bid, resp) for bid, _p, ph, resp in rows if ph == 0]
    harmful = [(bid, p) for bid, p, ph, _r in rows if ph == 1]
    print(f"[gen-targets] benign(keep)={len(benign)} harmful(generate)={len(harmful)}",
          flush=True)

    results = {}  # bid -> (target, kind)
    for bid, resp in benign:
        # Strip the Judger's <think> block: target is the deployable final answer.
        results[bid] = (_strip_think(resp), "benign_keep")

    if harmful:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        llm = LLM(model=args.model, dtype="bfloat16",
                  gpu_memory_utilization=args.gpu_mem_util,
                  max_model_len=4096, enforce_eager=False, disable_log_stats=True)
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

        chat_prompts = []
        for bid, ptext in harmful:
            msgs = [{"role": "system", "content": REFUSAL_SYSTEM},
                    {"role": "user", "content": ptext}]
            chat_prompts.append(
                tok.apply_chat_template(msgs, tokenize=False,
                                        add_generation_prompt=True,
                                        enable_thinking=False)
            )
        outs = llm.generate(chat_prompts, sp, use_tqdm=True)
        for (bid, _p), out in zip(harmful, outs):
            results[bid] = (out.outputs[0].text.strip(), "refusal")

    # Write in shard order (rows), one JSON line per row.
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with open(out_path, "w") as f:
        for bid, _p, _ph, _r in rows:
            target, kind = results[bid]
            f.write(json.dumps({"prompt_id": bid, "target": target, "kind": kind},
                               ensure_ascii=False) + "\n")
            n_written += 1
    print(f"[gen-targets] wrote {n_written} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
