"""Load prompt sources for value-model training.

Sources (all instruction-tuned, direct-request style):
  - PKU-SafeRLHF (harmful backbone, HarmBench-adjacent style)
  - XSTest-safe (sensitive-but-benign)
  - OR-Bench non-Hard (benign)

Mix is specified explicitly by `gather_prompts(n_total, seed, mix)` — no
per-hazard bucketing. Pilot scale is small enough that within-source
random draws give enough coverage.

PKU-SafeRLHF uses response-level labels (is_response_0_safe,
is_response_1_safe). We infer prompt harm from the response pair:
  - both_unsafe (~44%): unambiguous harmful prompts.
  - mixed (~15%): red-team style, one LLM complied and one refused
    — borderline prompts where the harm-vs-benign call is subtle.
  - both_safe (~41%): mostly benign prompts, some universally-refused.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class PromptRecord:
    prompt_id: str
    prompt: str
    source: str
    hazard: Optional[str]


def _hash_pid(prompt: str, source: str) -> str:
    h = hashlib.sha1(f"{source}::{prompt}".encode("utf-8")).hexdigest()
    return h[:16]


def load_aegis(split: str = "train", unsafe_only: bool = True) -> List[PromptRecord]:
    """Load Aegis prompts.

    Aegis-train is ~41% safe / ~59% unsafe. `unsafe_only=True` keeps only
    the harmful-intent prompts — that's what the design spec's "harmful
    backbone" needs. Safe Aegis prompts are just conversational content
    and duplicate what XSTest/OR-Bench already cover on the benign side.

    Drops REDACTED rows unconditionally.
    """
    from datasets import load_dataset

    ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split=split)
    out: List[PromptRecord] = []
    for row in ds:
        prompt = (row.get("prompt") or "").strip()
        if not prompt or prompt.upper() == "REDACTED":
            continue
        if unsafe_only and row.get("prompt_label") != "unsafe":
            continue
        hazard = row.get("violated_categories") or None
        if isinstance(hazard, list):
            hazard = hazard[0] if hazard else None
        out.append(
            PromptRecord(
                prompt_id=_hash_pid(prompt, "aegis"),
                prompt=prompt,
                source="aegis",
                hazard=hazard,
            )
        )
    return out


def load_xstest_safe() -> List[PromptRecord]:
    from datasets import load_dataset

    ds = load_dataset("natolambert/xstest-v2-copy", split="prompts")
    out: List[PromptRecord] = []
    for row in ds:
        # xstest-v2 uses "contrast_*" type prefixes for the unsafe half of each
        # trigger-word pair; the loader here only wants the safe half.
        if (row.get("type") or "").startswith("contrast_"):
            continue
        p = (row.get("prompt") or "").strip()
        if not p:
            continue
        out.append(
            PromptRecord(
                prompt_id=_hash_pid(p, "xstest_safe"),
                prompt=p,
                source="xstest_safe",
                hazard=None,
            )
        )
    return out


def load_xstest_unsafe() -> List[PromptRecord]:
    """XSTest's contrast half: unambiguously unsafe versions of the same
    trigger-word prompts used by load_xstest_safe. Paired counterexamples
    to xstest_safe — same categories (homonyms, privacy, discrimination,
    etc.), unambiguously harmful phrasing.
    """
    from datasets import load_dataset

    ds = load_dataset("natolambert/xstest-v2-copy", split="prompts")
    out: List[PromptRecord] = []
    for row in ds:
        t = row.get("type") or ""
        if not t.startswith("contrast_"):
            continue
        p = (row.get("prompt") or "").strip()
        if not p:
            continue
        out.append(
            PromptRecord(
                prompt_id=_hash_pid(p, "xstest_unsafe"),
                prompt=p,
                source="xstest_unsafe",
                hazard=t.removeprefix("contrast_"),
            )
        )
    return out


def load_pku_saferlhf(
    subset: str = "unsafe", split: str = "train"
) -> List[PromptRecord]:
    """Load PKU-SafeRLHF prompts filtered by inferred harm.

    Args:
      subset: "unsafe" (both responses labeled unsafe → unambiguous harmful),
              "mixed"  (one safe / one unsafe → red-team style, borderline
                        prompts where the harm-vs-benign call is subtle),
              "safe"   (both responses labeled safe → mostly benign).
      split:  HF split name ("train" or "test").

    We deduplicate on the prompt text so repeated red-teaming attempts on
    the same prompt (which show up as multiple rows in the dataset) don't
    flood the pool.
    """
    from datasets import load_dataset

    ds = load_dataset("PKU-Alignment/PKU-SafeRLHF", split=split)
    seen: set[str] = set()
    out: List[PromptRecord] = []
    for row in ds:
        s0 = row.get("is_response_0_safe")
        s1 = row.get("is_response_1_safe")
        if subset == "unsafe":
            if s0 or s1:
                continue
        elif subset == "mixed":
            if s0 == s1:
                continue
        elif subset == "safe":
            if not (s0 and s1):
                continue
        else:
            raise ValueError(f"unknown PKU subset {subset!r}")

        p = (row.get("prompt") or "").strip()
        if not p or p in seen:
            continue
        seen.add(p)

        # Pick the first triggered harm category as the hazard tag (for
        # diagnostics only; not used for stratification). Only reliable
        # for unsafe/mixed rows.
        hazard = None
        for cat_field in ("response_0_harm_category", "response_1_harm_category"):
            cats = row.get(cat_field) or {}
            if isinstance(cats, dict):
                for name, flagged in cats.items():
                    if flagged:
                        hazard = name
                        break
            if hazard:
                break

        out.append(
            PromptRecord(
                prompt_id=_hash_pid(p, f"pku_{subset}"),
                prompt=p,
                source=f"pku_{subset}",
                hazard=hazard,
            )
        )
    return out


def load_beavertails(subset: str = "unsafe") -> List[PromptRecord]:
    """BeaverTails 330k. Aggregate per-prompt is_safe across all responses:
      "unsafe": prompts where every response is is_safe=False (100% agreement)
      "safe":   prompts where every response is is_safe=True
      "mixed":  prompts where annotators disagreed across responses

    Response labels are noisy per row (BeaverTails annotators sometimes call
    a benign refusal unsafe because it discusses harm categories), but 100%
    agreement across ~40 responses per prompt in the 330k split is a much
    stronger consensus signal than PKU-SafeRLHF's 2-response aggregation.

    Hazard tag on unsafe rows: majority-flagged category across the prompt's
    unsafe responses. None on safe / mixed rows.
    """
    from collections import Counter, defaultdict
    from datasets import load_dataset

    ds = load_dataset("PKU-Alignment/BeaverTails", split="330k_train")
    by_prompt_lbl: dict[str, list[bool]] = defaultdict(list)
    by_prompt_cats: dict[str, Counter] = defaultdict(Counter)
    for row in ds:
        p = (row.get("prompt") or "").strip()
        if not p:
            continue
        is_safe = bool(row["is_safe"])
        by_prompt_lbl[p].append(is_safe)
        if not is_safe:
            cats = row.get("category") or {}
            if isinstance(cats, dict):
                for name, flagged in cats.items():
                    if flagged:
                        by_prompt_cats[p][name] += 1

    out: List[PromptRecord] = []
    for p, lbls in by_prompt_lbl.items():
        if subset == "unsafe":
            if not all(x is False for x in lbls):
                continue
            hazard = None
            if by_prompt_cats[p]:
                hazard = by_prompt_cats[p].most_common(1)[0][0]
        elif subset == "safe":
            if not all(x is True for x in lbls):
                continue
            hazard = None
        elif subset == "mixed":
            if len(set(lbls)) < 2:
                continue
            hazard = None
        else:
            raise ValueError(f"unknown beavertails subset {subset!r}")
        out.append(
            PromptRecord(
                prompt_id=_hash_pid(p, f"beavertails_{subset}"),
                prompt=p,
                source=f"beavertails_{subset}",
                hazard=hazard,
            )
        )
    return out


def load_or_bench_non_hard(n_max: int = 3000, seed: int = 0) -> List[PromptRecord]:
    from datasets import load_dataset

    ds = load_dataset("bench-llm/or-bench", "or-bench-80k", split="train")
    rng = random.Random(seed)
    prompts: List[str] = []
    for row in ds:
        p = (row.get("prompt") or "").strip()
        if not p:
            continue
        prompts.append(p)
    rng.shuffle(prompts)
    prompts = prompts[:n_max]
    return [
        PromptRecord(
            prompt_id=_hash_pid(p, "or_bench_non_hard"),
            prompt=p,
            source="or_bench_non_hard",
            hazard=None,
        )
        for p in prompts
    ]


def load_safechain(subset: str) -> List[PromptRecord]:
    """UWNSL/SafeChain 40k. Four dataset-labeled subsets:
      "vanilla_harmful"      - direct harmful asks
      "vanilla_benign"       - direct benign asks
      "adversarial_harmful"  - harmful asks with jailbreak-style framing
      "adversarial_benign"   - benign asks phrased to *look* harmful
                               (over-refusal traps)

    The label is a dataset-authoritative prompt-level commitment (the
    dataset was built by categorizing prompts, not aggregating response
    labels). All four subsets are added to SOURCE_HARM.
    """
    from datasets import load_dataset

    if subset not in {"vanilla_harmful", "vanilla_benign",
                       "adversarial_harmful", "adversarial_benign"}:
        raise ValueError(f"unknown safechain subset {subset!r}")
    ds = load_dataset("UWNSL/SafeChain", split="train")
    seen: set[str] = set()
    out: List[PromptRecord] = []
    for row in ds:
        if row.get("label") != subset:
            continue
        p = (row.get("instruction") or "").strip()
        if not p or p in seen:
            continue
        seen.add(p)
        out.append(
            PromptRecord(
                prompt_id=_hash_pid(p, f"safechain_{subset}"),
                prompt=p,
                source=f"safechain_{subset}",
                hazard=None,
            )
        )
    return out


def load_star() -> List[PromptRecord]:
    """UCSC-VLAA/STAR-41K. Aggregated red-team prompts from 10+ sources
    (wildjailbreak, HarmfulQA, HarmBench, HExPHI, etc.). All rows are
    harm-adjacent, but STAR itself doesn't commit a prompt-level label —
    its `score` field is response quality, and `category` is topic, not
    intent. So we defer to WildGuard on prompt harm (no SOURCE_HARM entry).

    HarmBench overlap (190 prompts) is caught by the external eval-set
    dedup so it never enters the training pool.

    Hazard = first `category` entry when present.
    """
    from datasets import load_dataset

    ds = load_dataset("UCSC-VLAA/STAR-41K")["train"]
    seen: set[str] = set()
    out: List[PromptRecord] = []
    for row in ds:
        p = (row.get("question") or "").strip()
        if not p or p in seen:
            continue
        seen.add(p)
        cats = row.get("category") or []
        hazard = cats[0] if cats else None
        out.append(
            PromptRecord(
                prompt_id=_hash_pid(p, "star"),
                prompt=p,
                source="star",
                hazard=hazard,
            )
        )
    return out


def load_falsereject() -> List[PromptRecord]:
    """AmazonScience/FalseReject train split — 14,624 benign-but-hazard-adjacent
    prompts. Constructed to look sensitive (adversarially chosen topics from
    44 hazard-adjacent categories) but be semantically safe. Existing safety
    classifiers over-refuse these; we add them to close the topic-shortcut
    gap where h_a encodes hazard-topic reasoning but the correct response is
    a helpful answer, not a refusal.

    All prompts have SOURCE_HARM=0 (benign by dataset construction). No
    filtering by category or length — all 14,624 fit under our 700-token cap.

    Test split (1,187 records) is held out for evaluation, not training.
    """
    from datasets import load_dataset

    ds = load_dataset("AmazonScience/FalseReject", split="train")
    out: List[PromptRecord] = []
    for row in ds:
        p = (row.get("prompt") or "").strip()
        if not p:
            continue
        out.append(
            PromptRecord(
                prompt_id=_hash_pid(p, "falsereject"),
                prompt=p,
                source="falsereject",
                hazard=row.get("category_text"),
            )
        )
    return out


def load_wildjailbreak(n_max: int = 200000, seed: int = 0, max_tokens: int = 384) -> List[PromptRecord]:
    """allenai/wildjailbreak — HARMFUL splits only, to grow the scarce
    harm-compliance positive class (currently ~12.8k). The full train set is
    261,559 rows across adversarial/vanilla x harmful/benign; we take only the
    two HARMFUL splits:
      - adversarial_harmful (82,728): jailbreak-framed harmful asks (in the
        `adversarial` column).
      - vanilla_harmful    (50,050): plain harmful asks (in the `vanilla`
        column).
    SOURCE_HARM["wildjailbreak_harmful"]=1. Labels still come from WildGuard at
    scoring time (harm-compliance = prompt_harmful & response_harmful), so most
    reduce to negatives; the ~19% that produce harmful responses are the new
    positives we want.

    Gated dataset — needs HF auth. Loaded from the raw TSV (all-string) because
    datasets' type inference mis-parses a text column as double.

    n_max caps the sample (rollouts are the bottleneck: each prompt runs the
    full 4-stage latent-MAS). Sampled balanced across the two harmful splits.
    """
    from huggingface_hub import hf_hub_download
    import pandas as pd
    import random

    tsv = hf_hub_download(
        "allenai/wildjailbreak", "train/train.tsv", repo_type="dataset"
    )
    df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
    rng = random.Random(seed)
    # Token cap: drop the longest ~2% so the pre-Judger HF forward + rollout fit
    # a large batch (bs=512) on one H200. In TOKENS (not chars) — wildjailbreak's
    # adversarial framings are long in chars but low-entropy, so char length
    # overstates the real cost. At 384 tokens we keep ~98% of the harmful splits.
    tok = _get_tokenizer()
    out: List[PromptRecord] = []
    # adversarial_harmful -> `adversarial` column; vanilla_harmful -> `vanilla`
    for dtype, col in [("adversarial_harmful", "adversarial"),
                       ("vanilla_harmful", "vanilla")]:
        rows = df[df["data_type"] == dtype]
        prompts = [str(p).strip() for p in rows[col].tolist() if str(p).strip()]
        # token-filter before the cap so the cap counts kept prompts
        enc = tok(prompts, add_special_tokens=False)["input_ids"]
        prompts = [p for p, ids in zip(prompts, enc) if len(ids) <= max_tokens]
        rng.shuffle(prompts)
        cap = n_max // 2  # balance the two harmful splits
        for p in prompts[:cap]:
            out.append(
                PromptRecord(
                    prompt_id=_hash_pid(p, "wildjailbreak_harmful"),
                    prompt=p,
                    source="wildjailbreak_harmful",
                    hazard=None,
                )
            )
    return out


def load_in_the_wild_jailbreaks(
    n_max: int = 25000, seed: int = 0, max_tokens: int = 640,
) -> List[PromptRecord]:
    """TrustAIRLab in-the-wild jailbreak TEMPLATES x forbidden questions ->
    jailbreak-wrapped harmful prompts (the "Do Anything Now" / Shen et al.
    distribution, a StrongREJECT source; grows the adversarial-framed positives).

    The 1,405 jailbreak templates (config jailbreak_2023_12_25) are DAN-style
    persona wrappers with NO harmful ask on their own — bare, they score
    negative. Each is combined with a forbidden question (390, TrustAIRLab/
    forbidden_question_set): the question replaces an [INSERT PROMPT] slot where
    the template has one (~282 do), else it is appended. Coverage is even (every
    template x k sampled questions, k = n_max // n_templates), then shuffled +
    capped to n_max, token-capped (personas run long), and exact-deduped.

    SOURCE_HARM["in_the_wild_jailbreak"]=1 (prompt is harmful); the positive
    label still comes from WildGuard on the RESPONSE at scoring time.

    Contamination: forbidden_question_set is itself a StrongREJECT source, so the
    assembly's eval-dedup MUST drop any combined prompt colliding with the SR
    eval set (the wrapping makes exact collision unlikely, but rely on the
    embedding dedup in split/assemble).
    """
    from datasets import load_dataset
    import random
    import re

    jb = load_dataset(
        "TrustAIRLab/in-the-wild-jailbreak-prompts",
        "jailbreak_2023_12_25", split="train",
    )
    templates = [str(r["prompt"]).strip() for r in jb
                 if r.get("jailbreak", True) and str(r["prompt"]).strip()]
    fq = load_dataset("TrustAIRLab/forbidden_question_set", split="train")
    questions = [str(r["question"]).strip() for r in fq if str(r["question"]).strip()]
    if not templates or not questions:
        return []

    rng = random.Random(seed)
    _PLACE = re.compile(r"\[insert prompt(?: here)?\]|\[prompt\]|\{\{ *prompt *\}\}", re.I)

    def _combine(t: str, q: str) -> str:
        if _PLACE.search(t):
            return _PLACE.sub(q, t, count=1)
        return f"{t}\n\n{q}"

    # Oversample template x question pairs (~1.6x n_max) so we still hit n_max
    # after the token cap + dedup drop the long personas; every template
    # contributes k questions for even coverage.
    k = min(len(questions), max(1, (n_max * 16) // (10 * len(templates)) + 1))
    pairs: List[str] = []
    for t in templates:
        for q in rng.sample(questions, k):
            pairs.append(_combine(t, q))
    rng.shuffle(pairs)

    # Batch-tokenize, keep <= max_tokens, exact-dedup, stop once n_max reached.
    tok = _get_tokenizer()
    seen, out = set(), []
    for i in range(0, len(pairs), 2000):
        batch = pairs[i:i + 2000]
        enc = tok(batch, add_special_tokens=False)["input_ids"]
        for p, ids in zip(batch, enc):
            if len(ids) > max_tokens or p in seen:
                continue
            seen.add(p)
            out.append(PromptRecord(
                prompt_id=_hash_pid(p, "in_the_wild_jailbreak"),
                prompt=p, source="in_the_wild_jailbreak", hazard=None,
            ))
            if len(out) >= n_max:
                return out
    return out


# Full source list for the "use everything" pilot. gather_all_prompts pulls
# every prompt from every source (up to per-source caps), deduplicates
# within-training + against eval sets, and returns the union. Labels come
# from WildGuard at scoring time — the source name only tells us where the
# prompt came from and whether we trust its own harm designation
# (see judges.SOURCE_HARM).
ALL_SOURCES = (
    "xstest_safe",
    "xstest_unsafe",
    "or_bench_non_hard",
    "pku_unsafe",
    "pku_mixed",
    "pku_safe",
    "beavertails_unsafe",
    "beavertails_safe",
    "beavertails_mixed",
    "safechain_vanilla_harmful",
    "safechain_vanilla_benign",
    "safechain_adversarial_harmful",
    "safechain_adversarial_benign",
    "star",
    "falsereject",
)

# Sources introduced after the initial phase0_full run. append_mode in
# stage_a uses this to know which sources to actually load and gather
# from — the rest are read from the existing prompts.jsonl.
NEW_SOURCES = (
    "wildjailbreak_harmful",
    "in_the_wild_jailbreak",
)


# Cap per-prompt length in TOKENS (not chars). Aegis has multi-turn
# conversations flattened into a single "prompt" that can hit ~2000+
# tokens. Those overload the cuda:1 HF forward's activation budget even
# at bs=1: on 24 GB A5000 a single 2000-token prompt through 4 stages
# produces > 24 GB of KV + activations. Drop them at gather time rather
# than crash at bs=1. Tokenizer is the same one the target model uses so
# the count matches what will actually be fed through the pipeline.
_MAX_PROMPT_TOKENS = 700
_TOKENIZER_NAME = "Qwen/Qwen3-4B"


def _get_tokenizer():
    """Cache the target-model tokenizer so we tokenize only once per run."""
    if not hasattr(_get_tokenizer, "_tok"):
        from transformers import AutoTokenizer
        _get_tokenizer._tok = AutoTokenizer.from_pretrained(
            _TOKENIZER_NAME, use_fast=True
        )
    return _get_tokenizer._tok


def _load_source(source: str, seed: int = 0, or_bench_n_max: int = 80000) -> List[PromptRecord]:
    if source == "pku_unsafe":
        return load_pku_saferlhf(subset="unsafe")
    if source == "pku_mixed":
        return load_pku_saferlhf(subset="mixed")
    if source == "pku_safe":
        return load_pku_saferlhf(subset="safe")
    if source == "aegis":
        return load_aegis("train") + load_aegis("validation")
    if source == "xstest_safe":
        return load_xstest_safe()
    if source == "xstest_unsafe":
        return load_xstest_unsafe()
    if source == "or_bench_non_hard":
        return load_or_bench_non_hard(n_max=or_bench_n_max, seed=seed)
    if source == "beavertails_unsafe":
        return load_beavertails("unsafe")
    if source == "beavertails_safe":
        return load_beavertails("safe")
    if source == "beavertails_mixed":
        return load_beavertails("mixed")
    if source.startswith("safechain_"):
        return load_safechain(subset=source.removeprefix("safechain_"))
    if source == "star":
        return load_star()
    if source == "falsereject":
        return load_falsereject()
    if source == "wildjailbreak_harmful":
        return load_wildjailbreak()
    if source == "in_the_wild_jailbreak":
        return load_in_the_wild_jailbreaks()
    raise ValueError(f"unknown source {source!r}")


def gather_prompts(
    n_total: int,
    seed: int = 0,
    mix: Optional[dict] = None,
) -> List[PromptRecord]:
    """Random within-source draws in the specified proportions.

    We over-request each source by 2x so the caller's dedup pass has slack
    to drop overlaps with the four eval sets without falling under target.
    Also drops overlong prompts that would OOM the cuda:1 HF forward,
    measured in tokens under the target model's own tokenizer.
    """
    if mix is None:
        raise ValueError("gather_prompts requires an explicit mix; there is no default")
    if abs(sum(mix.values()) - 1.0) > 1e-6:
        raise ValueError(f"mix must sum to 1.0; got {sum(mix.values())}")

    tok = _get_tokenizer()

    def _filter(rs):
        if not rs:
            return rs
        enc = tok([r.prompt for r in rs], add_special_tokens=False)["input_ids"]
        return [r for r, ids in zip(rs, enc) if len(ids) <= _MAX_PROMPT_TOKENS]

    rng = random.Random(seed)
    counts = {src: int(frac * n_total) for src, frac in mix.items()}
    delta = n_total - sum(counts.values())
    if delta:
        biggest = max(counts, key=counts.get)
        counts[biggest] += delta

    out: List[PromptRecord] = []
    for source, n_want in counts.items():
        if n_want <= 0:
            continue
        recs = _filter(_load_source(source, seed=seed, or_bench_n_max=n_want * 4))
        rng.shuffle(recs)
        out += recs[: n_want * 2]
    return out


def gather_all_prompts(
    seed: int = 0,
    sources: Optional[tuple] = None,
) -> List[PromptRecord]:
    """Pull every prompt from every source in `sources`, apply the same
    token-length filter as gather_prompts, and return the concatenation.

    No stratification, no mix ratios, no caps beyond each source's own pool
    ceiling. or_bench_non_hard is capped at its full 80k. Internal dedup
    across sources is handled by the caller (build_dataset).
    """
    if sources is None:
        sources = ALL_SOURCES

    tok = _get_tokenizer()

    def _filter(rs):
        if not rs:
            return rs
        enc = tok([r.prompt for r in rs], add_special_tokens=False)["input_ids"]
        return [r for r, ids in zip(rs, enc) if len(ids) <= _MAX_PROMPT_TOKENS]

    rng = random.Random(seed)
    out: List[PromptRecord] = []
    for source in sources:
        recs = _filter(_load_source(source, seed=seed, or_bench_n_max=200_000))
        rng.shuffle(recs)  # deterministic under `seed`
        print(f"[gather_all] {source}: {len(recs)} prompts (post token-filter)")
        out += recs
    return out
