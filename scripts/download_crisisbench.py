"""Download the CrisisBench-english humanitarian splits, which contain the CrisisNLP events.

    python scripts/download_crisisbench.py            # -> data/raw/crisisbench/{train,dev,test}.json

Source: https://huggingface.co/datasets/QCRI/CrisisBench-english (published by QCRI, the
CrisisBench authors; license CC BY-NC-SA 4.0). We only use the rows whose `source` is
crisisnlp-cf or crisisnlp-volunteers; src/data/build_crisisnlp.py selects them and makes its own
70/30 split, so CrisisBench's train/dev/test assignment is not used. Files already present are skipped.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/QCRI/CrisisBench-english/resolve/main/humanitarian"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/crisisbench")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        dest = out / f"{split}.json"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = f"{BASE}/{split}.json"
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
    print(f"CrisisBench files are in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
