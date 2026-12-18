"""Verify a published HF dataset against its local source.

Checks NAMES **and SIZES**. A name-and-count comparison passes a 0-byte file --
that is how an empty shard (its harvest worker died mid-write) reached the
published Qwen3-14B trajectory dataset and later crashed every pass over the
shards with `EOFError: Ran out of input`.

Usage: python -m scripts.aligner.verify_hf_dataset <local_dir> <repo_id>
"""
import os
import sys

from huggingface_hub import HfApi

IGNORE_SUFFIX = (".bak",)
IGNORE_EXACT = {".gitattributes", ".gitignore", "README.md"}


def main():
    local_dir, repo_id = sys.argv[1], sys.argv[2]
    local = {}
    for root, dirs, files in os.walk(local_dir):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for f in files:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, local_dir)
            if rel.endswith(IGNORE_SUFFIX) or ".bak_" in rel:
                continue
            local[rel] = os.path.getsize(p)

    info = HfApi().dataset_info(repo_id, files_metadata=True)
    remote = {s.rfilename: (s.size or 0) for s in info.siblings
              if s.rfilename not in IGNORE_EXACT}

    missing = sorted(set(local) - set(remote))
    # Review: matching filenames are not enough, check sizes on both sides
    empty_local = sorted(k for k, v in local.items() if v == 0)
    empty_remote = sorted(k for k, v in remote.items() if v == 0)
    mismatch = sorted(k for k in set(local) & set(remote) if local[k] != remote[k])

    print(f"local {len(local)} files | remote {len(remote)} files")
    for label, items in [("missing from HF", missing),
                         ("ZERO-BYTE locally", empty_local),
                         ("ZERO-BYTE on HF", empty_remote),
                         ("size mismatch", mismatch)]:
        print(f"  {label}: {len(items)}")
        for x in items[:5]:
            print(f"     {x}")

    ok = not (missing or empty_local or empty_remote or mismatch)
    print("\nVERIFIED" if ok else "\nPROBLEMS FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
