"""RQ2: what do the missed urgent requests hinge on? Integrated Gradients and LIME (task 9).

    python -m analysis.rq2_attributions                 # GPU job; all 12 RQ3 events x 3 seeds
    python -m analysis.rq2_attributions --seeds 0       # quicker

For each of the 12 RQ3 events (rq3.events) and seed, load the saved loeo-<event> DistilBERT model (task 6;
it never saw the event) and take the event's urgent test tweets it misses (true requests_or_urgent_needs,
predicted something else). For each missed tweet, explain the class the model predicted instead:
  - Integrated Gradients (Captum, LayerIntegratedGradients on the embedding layer; baseline = [PAD] at every
    word piece, [CLS]/[SEP] kept), word-piece attributions summed per word;
  - LIME (LimeTextExplainer, `lime_samples` perturbations, bag of words).
The top_k words with the largest positive attribution are what the wrong prediction hinged on. Each word gets
one category, checked in this order:
  need      in the need-word list (rq2.attributions.need_words): general need words
  regional  frequent in the held-out event and rare in the training events (regional_min_count, regional_ratio):
            event-specific vocabulary such as local place names and regional terms
  entity    starts with a capital letter and has a lower-case letter: a rough proxy for other named entities
  other     everything else (function words, <USER>/<URL> placeholders, ...)
Punctuation is never ranked.

Outputs (results/tables, results/figures; tweet texts are never written):
  rq2_attr_words__distilbert.csv       one row per (event, seed, method, missed tweet, rank): word, category, weight
  rq2_attr_categories__distilbert.csv  share of top-k words per category, by method x income and by event
  rq2_attr_top_words__distilbert.csv   most frequent top-k words per method x income (>= min_word_count tweets)
  rq2_attr_agreement__distilbert.csv   overlap of the IG and LIME top-k words per tweet, by income
  rq2_attr_categories__distilbert.png
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.train import model_dir
from src.utils import load_config, load_events, prediction_path

CATEGORIES = ["need", "regional", "entity", "other"]
WORD_RE = re.compile(r"\w+")


# ---- word categories --------------------------------------------------------------------------
def word_counts(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update(w.lower() for w in WORD_RE.findall(t))
    return c


def regional_words(event_texts, train_texts, min_count: int, ratio: float) -> set[str]:
    ev, tr = word_counts(event_texts), word_counts(train_texts)
    n_ev, n_tr = sum(ev.values()) or 1, sum(tr.values()) or 1
    return {w for w, c in ev.items()
            if c >= min_count and (c / n_ev) / ((tr.get(w, 0) + 1) / n_tr) >= ratio}


def categorize(word: str, need: set[str], regional: set[str]) -> str:
    lw = word.lower()
    if lw in need:
        return "need"
    if lw in regional:
        return "regional"
    if word[:1].isupper() and any(ch.islower() for ch in word):
        return "entity"
    return "other"


def is_word(w: str) -> bool:
    return bool(WORD_RE.search(w))


# ---- attribution methods ----------------------------------------------------------------------
def ig_words(clf, texts, targets, steps: int, batch: int):
    """Integrated Gradients per word: list (one per text) of [(word, attribution), ...]."""
    import torch
    from captum.attr import LayerIntegratedGradients
    model, tok = clf.model, clf.tokenizer
    model.eval()
    emb = getattr(model, model.base_model_prefix).embeddings
    lig = LayerIntegratedGradients(lambda ids, mask: model(input_ids=ids, attention_mask=mask).logits, emb)
    out = []
    for s in range(0, len(texts), batch):
        part = list(texts[s:s + batch])
        enc = tok(part, truncation=True, max_length=clf.settings["max_length"], padding="max_length",
                  return_offsets_mapping=True, return_special_tokens_mask=True, return_tensors="pt")
        ids, mask = enc["input_ids"].to(clf.device), enc["attention_mask"].to(clf.device)
        base = ids.clone()
        base[(enc["special_tokens_mask"].to(clf.device) == 0) & (mask == 1)] = tok.pad_token_id
        attr = lig.attribute(ids, baselines=base, additional_forward_args=(mask,),
                             target=torch.tensor(targets[s:s + batch], device=clf.device),
                             n_steps=steps, internal_batch_size=batch * 4)
        attr = attr.sum(-1).detach().float().cpu().numpy()
        for i, text in enumerate(part):
            spans: dict[int, list] = {}
            for j, wid in enumerate(enc.word_ids(i)):
                if wid is None:
                    continue
                a, b = enc["offset_mapping"][i][j].tolist()
                sp = spans.setdefault(wid, [a, b, 0.0])
                sp[0], sp[1], sp[2] = min(sp[0], a), max(sp[1], b), sp[2] + float(attr[i, j])
            out.append([(text[a:b], v) for a, b, v in spans.values()])
    return out


def lime_words(clf, texts, targets, n_samples: int, n_features: int, seed: int):
    from lime.lime_text import LimeTextExplainer
    def proba(xs):
        z = clf.scores(list(xs))
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)
    ex = LimeTextExplainer(class_names=clf.classes_, bow=True, random_state=seed)
    out = []
    for text, t in zip(texts, targets):
        e = ex.explain_instance(text, proba, labels=(int(t),), num_features=n_features, num_samples=n_samples)
        out.append(list(e.as_list(label=int(t))))
    return out


def top_positive(pairs, k: int):
    pairs = [(w, v) for w, v in pairs if is_word(w) and v > 0]
    return sorted(pairs, key=lambda p: -p[1])[:k]


# ---- driver -----------------------------------------------------------------------------------
def missed_urgent(cfg, df, event: str, seed: int) -> pd.DataFrame:
    p = prediction_path(cfg, "distilbert", f"loeo-{event}", seed)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (task 6)")
    pr = pd.read_csv(p, dtype={"tweet_id": str})
    urgent = cfg["labels"]["urgent"]
    m = pr[(pr.true_label == urgent) & (pr.pred_label != urgent)][["tweet_id", "pred_label"]]
    text = df[(df.event == event) & (df.split == "test")][["tweet_id", "text"]].astype({"tweet_id": str})
    return m.merge(text, on="tweet_id", how="left", validate="one_to_one")


def explain_event(cfg, df, event: str, seed: int, device=None) -> pd.DataFrame:
    from src.models.distilbert import DistilBERTClassifier
    a = cfg["rq2"]["attributions"]
    miss = missed_urgent(cfg, df, event, seed)
    if miss.empty:
        return pd.DataFrame()
    clf = DistilBERTClassifier.load(model_dir(cfg, "distilbert", f"loeo-{event}", seed), device=device, verbose=False)
    # explain the class the reloaded model predicts (fp32 here; the saved predictions may come from fp16)
    targets = clf.scores(miss.text.tolist()).argmax(1)
    agree = float(np.mean(np.asarray(clf.classes_)[targets] == miss.pred_label.values))
    other = df[(df.split == "train") & (df.event != event)]
    reg = regional_words(df[df.event == event].text, other.text, a["regional_min_count"], a["regional_ratio"])
    need = {w.lower() for w in a["need_words"]}
    rows = []
    results = {"ig": ig_words(clf, miss.text.tolist(), targets.tolist(), a["ig_steps"], a["ig_batch"]),
               "lime": lime_words(clf, miss.text.tolist(), targets, a["lime_samples"], a["lime_features"], seed)}
    for method, per_tweet in results.items():
        for i, pairs in enumerate(per_tweet):
            for rank, (w, v) in enumerate(top_positive(pairs, a["top_k"]), 1):
                rows.append({"event": event, "seed": seed, "method": method, "tweet": i,
                             "tweet_id": miss.tweet_id.iloc[i], "predicted": clf.classes_[targets[i]],
                             "rank": rank, "word": w, "category": categorize(w, need, reg), "weight": v})
    print(f"{event} seed {seed}: {len(miss)} missed urgent tweets, {len(reg)} regional words, "
          f"prediction match {agree:.0%}", flush=True)
    return pd.DataFrame(rows)


def summarize(words: pd.DataFrame, income: dict, min_count: int):
    w = words.assign(income=words.event.map(income))
    key = ["method", "income"]
    share = (w.groupby(key).category.value_counts(normalize=True).unstack(fill_value=0)
             .reindex(columns=CATEGORIES, fill_value=0))
    n = w.groupby(key).apply(lambda g: g[["event", "seed", "tweet"]].drop_duplicates().shape[0]).rename("n_missed")
    by_group = share.join(n).reset_index().assign(level="income")
    ev = (w.groupby(["method", "income", "event"]).category.value_counts(normalize=True).unstack(fill_value=0)
          .reindex(columns=CATEGORIES, fill_value=0))
    nev = w.groupby(["method", "income", "event"]).apply(
        lambda g: g[["seed", "tweet"]].drop_duplicates().shape[0]).rename("n_missed")
    by_event = ev.join(nev).reset_index().assign(level="event")
    cats = pd.concat([by_group, by_event], ignore_index=True)

    lw = w.assign(word=w.word.str.lower())
    tw = (lw.groupby(["method", "income", "word", "category"])
          .apply(lambda g: g[["event", "seed", "tweet"]].drop_duplicates().shape[0]).rename("n_tweets").reset_index())
    top = (tw[tw.n_tweets >= min_count].sort_values(["method", "income", "n_tweets"], ascending=[True, True, False])
           .groupby(["method", "income"]).head(20))

    sets = lw.groupby(["event", "seed", "tweet", "income", "method"]).word.apply(set).unstack("method")
    sets = sets.dropna()
    sets["overlap"] = [len(a & b) / max(len(a | b), 1) for a, b in zip(sets["ig"], sets["lime"])]
    agree = sets.reset_index().groupby("income").overlap.agg(["mean", "count"]).reset_index()
    return cats, top, agree


def category_figure(cats: pd.DataFrame, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    colors = {"need": "#4C72B0", "regional": "#DD8452", "entity": "#55A868", "other": "#BBBBBB"}
    g = cats[cats.level == "income"].sort_values(["method", "income"])
    labels = [f"{m.upper()} {i} (n={n})" for m, i, n in zip(g.method, g.income, g.n_missed)]
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(g) + 1.2))
    left = np.zeros(len(g))
    y = np.arange(len(g))[::-1]
    for c in CATEGORIES:
        ax.barh(y, 100 * g[c].values, left=left, color=colors[c], label=c, height=0.6)
        left += 100 * g[c].values
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the top words behind a missed urgent request (%)")
    ax.set_title("What missed urgent requests hinge on, unseen HIC vs LMIC events", loc="left", pad=24)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--events", nargs="+", default=None, help="default: rq3.events")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    att = cfg["rq2"]["attributions"]
    df = pd.read_parquet(a.data or Path(cfg["paths"]["processed"]) / "humaid.parquet")
    events = a.events or cfg["rq3"]["events"]
    seeds = a.seeds if a.seeds is not None else att["seeds"]
    income = {e["key"]: e["income"] for e in load_events(cfg)}

    parts = [explain_event(cfg, df, e, s, a.device) for s in seeds for e in events]
    words = pd.concat([p for p in parts if len(p)], ignore_index=True)
    if words.empty:
        print("No missed urgent tweets to explain", file=sys.stderr)
        return 1
    tables, figs = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["figures"])
    tables.mkdir(parents=True, exist_ok=True)
    words.drop(columns=["tweet_id"]).to_csv(tables / "rq2_attr_words__distilbert.csv", index=False)
    cats, top, agree = summarize(words, income, att["min_word_count"])
    cats.to_csv(tables / "rq2_attr_categories__distilbert.csv", index=False)
    top.to_csv(tables / "rq2_attr_top_words__distilbert.csv", index=False)
    agree.to_csv(tables / "rq2_attr_agreement__distilbert.csv", index=False)
    fig = category_figure(cats, figs / "rq2_attr_categories__distilbert.png")
    show = cats[cats.level == "income"].copy()
    for c in CATEGORIES:
        show[c] = (100 * show[c]).round(1)
    print(show[["method", "income", "n_missed", *CATEGORIES]].to_string(index=False))
    print("IG-LIME overlap of top words (Jaccard):\n" + agree.round(3).to_string(index=False))
    print(f"Wrote tables rq2_attr_*__distilbert.csv and {fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
