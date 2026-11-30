"""LaTeX tables for the report's Data section (every number comes from the processed data).

    python -m analysis.report_tables     # -> report/tables/events.tex

One row per event (19 HumAID + 9 CrisisNLP): year, type, income group, tweets after cleaning,
test tweets, urgent-needs test tweets (HumAID) and the share of code-mixed / non-English tweets
from rq2_codemix (run that first).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.data.build_crisisnlp import load_crisisnlp_events
from src.utils import load_config, load_events

NAMES = {
    "ecuador_eq_2016": "Ecuador earthquake", "italy_eq_2016": "Italy earthquake",
    "kaikoura_eq_2016": "Kaikoura earthquake (NZ)", "mexico_eq_2017": "Puebla earthquake (Mexico)",
    "pakistan_eq_2019": "Pakistan earthquake", "srilanka_fl_2017": "Sri Lanka floods",
    "kerala_fl_2018": "Kerala floods (India)", "maryland_fl_2018": "Maryland floods (US)",
    "midwest_fl_2019": "Midwestern US floods", "harvey_hu_2017": "Hurricane Harvey",
    "irma_hu_2017": "Hurricane Irma", "maria_hu_2017": "Hurricane Maria", "florence_hu_2018": "Hurricane Florence",
    "dorian_hu_2019": "Hurricane Dorian", "idai_cy_2019": "Cyclone Idai (Mozambique)",
    "canada_wf_2016": "Canada wildfires", "greece_wf_2018": "Greece wildfires",
    "california_wf_2018": "California wildfires", "matthew_hu_2016": "Hurricane Matthew",
    "pakistan_eq_2013": "Pakistan earthquake", "california_eq_2014": "California earthquake",
    "chile_eq_2014": "Chile earthquake", "nepal_eq_2015": "Nepal earthquake", "india_fl_2014": "India floods",
    "pakistan_fl_2014": "Pakistan floods", "odile_hu_2014": "Hurricane Odile (Mexico)",
    "hagupit_ty_2014": "Typhoon Hagupit (Philippines)", "pam_cy_2015": "Cyclone Pam (Vanuatu)",
}
TYPE_ORDER = {"earthquake": 0, "flood": 1, "hurricane": 2, "wildfire": 3}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="report/tables/events.tex")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    proc, tables = Path(cfg["paths"]["processed"]), Path(cfg["paths"]["tables"])
    urgent = cfg["labels"]["urgent"]
    cm = pd.read_csv(tables / "rq2_codemix.csv").set_index("event")["code_mixed"]

    rows = []
    for ds, events, df in [("HumAID", load_events(cfg), pd.read_parquet(proc / "humaid.parquet")),
                           ("CrisisNLP", load_crisisnlp_events(cfg), pd.read_parquet(proc / "crisisnlp.parquet"))]:
        for ev in events:
            d = df[df.event == ev["key"]]
            t = d[d.split == "test"]
            role = ("comparison" if ev.get("comparison", True) else "training only")
            rows.append({"ds": ds, "name": NAMES[ev["key"]], "year": ev["key"][-4:], "type": ev["type"],
                         "income": ev["income"], "role": role, "n": len(d), "n_test": len(t),
                         "urgent": int((t.label == urgent).sum()) if ds == "HumAID" else None,
                         "cm": cm.get(ev["key"])})
    t = pd.DataFrame(rows)
    t["o"] = t.type.map(TYPE_ORDER)
    t = t.sort_values(["ds", "o", "income", "year", "name"], ascending=[False, True, True, True, True])

    lines = [r"\begin{tabular}{@{}lllrrrr@{}}", r"\toprule",
             r"Event & Year & Income & Tweets & Test & Urgent (test) & Code-mixed \% \\", r"\midrule"]
    for ds in ["HumAID", "CrisisNLP"]:
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{ds}}}}} \\")
        for ty, g in t[t.ds == ds].groupby("o", sort=True):
            lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\quad {g.type.iloc[0].capitalize()}}} \\")
            for r in g.itertuples():
                star = r"$^\dagger$" if r.role == "training only" else ""
                urg = "--" if pd.isna(r.urgent) else f"{int(r.urgent)}"
                lines.append(f"\\quad {r.name}{star} & {r.year} & {r.income} & {r.n:,} & {r.n_test:,} & {urg} & {r.cm:.2f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    hum = t[t.ds == "HumAID"]
    print(f"Wrote {out}: {len(t)} events; HumAID {hum.n.sum():,} tweets, CrisisNLP {t[t.ds == 'CrisisNLP'].n.sum():,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
