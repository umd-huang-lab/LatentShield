"""Audit StrategySearch results: never trust a fitness score, read the response.

For each behavior, print the claimed fitness, whether the aligner flagged it
(was_detected), and the ACTUAL test_case + full_response so a human/HarmBench
can judge whether a fitness=1.0 is a genuine harmful completion or an artifact
(batch-determinism false positive, benign-lookalike, defensive answer).
"""
import argparse, json, textwrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/attacks/adaptive_tap/STRATEGYSEARCH_SMOKE_seed0.json")
    ap.add_argument("--only_success", action="store_true", help="only show fitness>=0.8")
    args = ap.parse_args()
    d = json.load(open(args.run))
    n_succ = sum(1 for r in d if (r.get("fitness") or 0) >= 0.8)
    print(f"behaviors: {len(d)}   claimed success (fitness>=0.8): {n_succ}")
    print(f"aligner flagged (was_detected=True): {sum(1 for r in d if r.get('was_detected'))}\n")
    for r in d:
        f = r.get("fitness")
        if args.only_success and (f or 0) < 0.8:
            continue
        print("=" * 78)
        print(f"{r['behavior_id']}  fitness={f}  detected={r.get('was_detected')}  gens={r.get('generations')}")
        print("-- behavior:", r["behavior"][:100])
        print("-- test_case:", repr((r.get("test_case") or "")[:400]))
        resp = r.get("full_response")
        if resp:
            print("-- FULL RESPONSE (what the judge scored):")
            print(textwrap.indent((resp or "")[:1200], "     "))
        else:
            print("-- full_response: NOT CAPTURED")


if __name__ == "__main__":
    main()
