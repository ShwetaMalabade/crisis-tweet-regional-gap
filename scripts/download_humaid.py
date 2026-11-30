"""Download the HumAID event-wise splits (all 19 events) from the authors' Hugging Face release.

    python scripts/download_humaid.py                 # -> data/raw/humaid/<event>/{train,dev,test}.json

Source: https://huggingface.co/datasets/QCRI/HumAID-events (published by QCRI, the HumAID
authors; license CC BY-NC-SA 4.0). These are the same per-event train/dev/test splits as the
paper; the released files hold 76,484 tweets (the paper's 77,196 minus the 712
dont_know_cant_judge tweets, which are not in the splits). Files already present are skipped.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import yaml

BASE = "https://huggingface.co/datasets/QCRI/HumAID-events/resolve/main"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/humaid")
    ap.add_argument("--events", default="configs/events.yaml")
    a = ap.parse_args(argv)
    events = yaml.safe_load(open(a.events))["events"]
    out = Path(a.out)
    for ev in events:
        for split in ("train", "dev", "test"):
            dest = out / ev["dir_hint"] / f"{split}.json"
            if dest.exists() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"{BASE}/{ev['dir_hint']}/{split}.json"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dest)
    print(f"HumAID files are in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
