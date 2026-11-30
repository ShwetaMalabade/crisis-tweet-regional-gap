"""Create a small FAKE dataset in the HumAID event-wise layout, for tests and dry runs.

    python scripts/make_synthetic_humaid.py --out data/raw/synthetic_humaid --per-split 40

It is not real data. It lets the whole pipeline (build -> train -> bootstrap -> meta-regression
-> forest plot) run end to end before HumAID is downloaded, and gives task 5 a quick way to
test the DistilBERT script. LMIC events get extra regional vocabulary so a gap shows up.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml

CLASS_WORDS = {
    "caution_and_advice": "warning stay indoors advisory avoid area",
    "displaced_people_and_evacuations": "evacuated shelter displaced families moved",
    "infrastructure_and_utility_damage": "bridge collapsed power outage road damaged",
    "injured_or_dead_people": "killed injured death toll victims hospital",
    "missing_or_found_people": "missing found person search family looking",
    "not_humanitarian": "lol game music watching weekend",
    "other_relevant_information": "update report officials say situation",
    "requests_or_urgent_needs": "need water food urgently please send help",
    "rescue_volunteering_or_donation_effort": "donate volunteers rescue teams relief",
    "sympathy_and_support": "prayers thoughts with everyone stay strong",
    "dont_know_cant_judge": "hmm not sure what",
}
REGIONAL = "relief camp pls kindly sir district taluk panchayat"
LMIC_WORDS = {   # how the same need is often phrased in the synthetic LMIC events
    "requests_or_urgent_needs": "pls send relief material camp stranded no ration",
    "rescue_volunteering_or_donation_effort": "relief collection centre seva drive",
    "displaced_people_and_evacuations": "relief camp shifted people taluk",
}
FILLER = "the a in at of today now people area city news via just".split()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synthetic_humaid")
    ap.add_argument("--per-split", type=int, default=40)
    ap.add_argument("--events", default="configs/events.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rnd = random.Random(a.seed)
    events = yaml.safe_load(open(a.events))["events"]
    sizes = {"train": a.per_split, "dev": max(5, a.per_split // 4), "test": a.per_split}
    labels = list(CLASS_WORDS)
    weights = [3, 2, 3, 3, 1, 3, 4, 2, 5, 3, 0.5]
    tid = 10 ** 17
    for ev in events:
        d = Path(a.out) / ev["dir_hint"]
        d.mkdir(parents=True, exist_ok=True)
        place = ev["key"].split("_")[0]
        for split, n in sizes.items():
            rows = ["tweet_id\ttweet_text\tclass_label"]
            for _ in range(n):
                y = rnd.choices(labels, weights)[0]
                words = CLASS_WORDS[y].split()
                if ev["income"] == "LMIC" and y in LMIC_WORDS and rnd.random() < 0.5:
                    words = LMIC_WORDS[y].split()          # region-specific way of saying it
                k = rnd.randint(1, 3)
                parts = rnd.sample(words, min(k, len(words))) + [place, f"#{place.title()}Disaster"]
                other = rnd.choice(labels)                  # overlap between classes
                parts += rnd.sample(CLASS_WORDS[other].split(), 2)
                parts += rnd.sample(FILLER, 3)
                if ev["income"] == "LMIC" and rnd.random() < 0.6:
                    parts += rnd.sample(REGIONAL.split(), 2)
                if rnd.random() < 0.2:
                    parts.append("https://t.co/abc123")
                if rnd.random() < 0.2:
                    parts.insert(0, "@someone")
                rnd.shuffle(parts)
                tid += 1
                rows.append(f"{tid}\t{' '.join(parts)}\t{y}")
            (d / f"{ev['dir_hint']}_{split}.tsv").write_text("\n".join(rows) + "\n")
    print(f"Wrote synthetic HumAID-style files for {len(events)} events to {a.out}")


if __name__ == "__main__":
    main()
