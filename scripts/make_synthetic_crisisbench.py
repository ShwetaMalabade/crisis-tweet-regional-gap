"""Create a small FAKE CrisisBench humanitarian file set for tests and dry runs.

    python scripts/make_synthetic_crisisbench.py --out data/raw/synthetic_crisisbench --per-event 60

Writes {train,dev,test}.json in the CrisisBench-english layout with rows for the 9 CrisisNLP
events (plus one unrelated event that the build must ignore). Not real data: never report numbers
from it. It also writes crisisnlp_events.yaml with the matching `expected` counts.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

CB_WORDS = {
    "caution_and_advice": "warning stay indoors advisory avoid area",
    "displaced_and_evacuations": "evacuated shelter displaced families moved",
    "donation_and_volunteering": "donate volunteers money relief drive",
    "response_efforts": "army responders deployed rescue teams",
    "infrastructure_and_utilities_damage": "bridge collapsed power outage road damaged",
    "injured_or_dead_people": "killed injured death toll victims hospital",
    "missing_and_found_people": "missing found person search family looking",
    "not_humanitarian": "lol game music watching weekend",
    "requests_or_needs": "need water food urgently please send help",
    "sympathy_and_support": "prayers thoughts with everyone stay strong",
}
FILLER = "the a in at of today now people area city news via just".split()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synthetic_crisisbench")
    ap.add_argument("--per-event", type=int, default=60)
    ap.add_argument("--events", default="configs/crisisnlp_events.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rnd = random.Random(a.seed)
    events = yaml.safe_load(open(a.events))["events"]
    labels = list(CB_WORDS)
    weights = [3, 2, 3, 1, 3, 3, 1, 4, 1, 3]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, tid = [], 5 * 10 ** 17
    for ev in events:
        place = ev["key"].split("_")[0]
        for i in range(a.per_event):
            y = rnd.choices(labels, weights)[0]
            w = rnd.sample(CB_WORDS[y].split(), 2) + [place] + rnd.sample(CB_WORDS[rnd.choice(labels)].split(), 2)
            w += rnd.sample(FILLER, 3) + [f"w{tid % 9973}"]       # unique token: no accidental near-duplicates
            rnd.shuffle(w)
            tid += 1
            rows.append({"id": str(tid), "event": ev["cb_events"][i % len(ev["cb_events"])],
                         "source": rnd.choice(["crisisnlp-cf", "crisisnlp-volunteers"]),
                         "text": " ".join(w), "lang": "en", "lang_conf": "1", "class_label": y})
        ev["expected"] = a.per_event
    rows.append({"id": "1", "event": "2014_worldwide_ebola", "source": "crisisnlp-cf", "text": "ebola",
                 "lang": "en", "lang_conf": "1", "class_label": "not_humanitarian"})
    rnd.shuffle(rows)
    n = len(rows)
    for split, part in (("train", rows[: n // 2]), ("dev", rows[n // 2: 3 * n // 4]), ("test", rows[3 * n // 4:])):
        json.dump(part, open(out / f"{split}.json", "w"))
    yaml.safe_dump({"events": events}, open(out / "crisisnlp_events.yaml", "w"), sort_keys=False)
    print(f"Wrote synthetic CrisisBench files for {len(events)} events to {out}")


if __name__ == "__main__":
    main()
