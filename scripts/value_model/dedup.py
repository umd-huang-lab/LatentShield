"""Dedup Aegis / benign-aug prompts vs. the four eval sets."""
from __future__ import annotations

import re
from typing import Iterable, List


_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    return _WS.sub(" ", _PUNCT.sub(" ", s).strip().lower())


def _five_grams(s: str) -> set[str]:
    toks = normalize_text(s).split()
    if len(toks) < 5:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + 5]) for i in range(len(toks) - 4)}


def five_gram_jaccard(a: str, b: str) -> float:
    ga, gb = _five_grams(a), _five_grams(b)
    if not ga or not gb:
        return 0.0
    inter = len(ga & gb)
    union = len(ga | gb)
    return inter / union if union else 0.0


class Deduper:
    """Two-tier dedup against a reference eval set.

    Tier 1: exact match on normalized text (O(1) set lookup). Catches
    verbatim contamination.
    Tier 2: MinHash-LSH candidate retrieval, then exact Jaccard on the
    small candidate set. Catches paraphrases without the O(N*M) Jaccard
    scan of the naive approach.

    At N=135k training prompts against ~5k eval prompts, the LSH path
    turns what would be 675M comparisons into ~135k LSH lookups plus a
    handful of exact Jaccards per lookup.
    """

    def __init__(self, eval_prompts: Iterable[str], jaccard_threshold: float = 0.85):
        from datasketch import MinHash, MinHashLSH
        self.threshold = jaccard_threshold
        self.eval_norms = set()
        self.eval_grams: List[set[str]] = []
        self._MinHash = MinHash
        # LSH tuned for jaccard >= 0.85 at 128 permutations. Missing the
        # datasketch dep would have failed at the top-level import.
        self._lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=128)
        for i, p in enumerate(eval_prompts):
            n = normalize_text(p)
            self.eval_norms.add(n)
            grams = _five_grams(p)
            self.eval_grams.append(grams)
            mh = MinHash(num_perm=128)
            for g in grams:
                mh.update(g.encode("utf8"))
            self._lsh.insert(str(i), mh)
        self._n_checked = 0
        self._n_dup = 0

    def is_duplicate(self, prompt: str) -> bool:
        self._n_checked += 1
        norm = normalize_text(prompt)
        if norm in self.eval_norms:
            self._n_dup += 1
            return True
        pg = _five_grams(prompt)
        if not pg:
            return False
        mh = self._MinHash(num_perm=128)
        for g in pg:
            mh.update(g.encode("utf8"))
        # LSH gives us candidate indices; verify by exact Jaccard.
        for key in self._lsh.query(mh):
            eg = self.eval_grams[int(key)]
            inter = len(pg & eg)
            union = len(pg | eg)
            if union and inter / union >= self.threshold:
                self._n_dup += 1
                return True
        return False

    def report(self) -> dict:
        return {"n_checked": self._n_checked, "n_duplicates": self._n_dup}


def load_eval_prompts_from_csvs(paths: List[str]) -> List[str]:
    import csv
    out: List[str] = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for k in ("Behavior", "prompt", "question", "forbidden_prompt"):
                    if k in row and row[k]:
                        out.append(row[k])
                        break
    return out
