"""Giai đoạn 1: thống kê dữ liệu (EDA) và mức nhiễu.
Đầu ra: outputs/eda/{summary.md, stats.csv, entity_types.csv, entity_types.png, samples.txt}"""
import argparse
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from common import load_split, get_entities, bio_violations, lookup_form, find_emb_vocab, TYPES, ROOT, OUT_ROOT

ELONG = re.compile(r"(.)\1\1", re.I)


def case_pattern(w):
    letters = [c for c in w if c.isalpha()]
    if not letters:
        return "no_letter"
    if all(c.islower() for c in letters):
        return "lower"
    if all(c.isupper() for c in letters):
        return "upper"
    if letters[0].isupper() and all(c.islower() for c in letters[1:]):
        return "title"
    return "mixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_ROOT / "eda"))
    ap.add_argument("--emb_vocab", default=None)
    ap.add_argument("--n_samples", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    emb_path, emb = find_emb_vocab(a.emb_vocab)
    data = {s: load_split(s) for s in ["train", "dev", "test"]}
    train_words = {w.lower() for toks, _ in data["train"] for w in toks}
    train_ents = set()
    for toks, tags in data["train"]:
        for s, e, t in get_entities(tags):
            train_ents.add((" ".join(toks[s:e]).lower(), t))

    rows, type_rows = [], []
    for split, sents in data.items():
        toks_all = [w for toks, _ in sents for w in toks]
        ents = [(toks, s, e, t) for toks, tags in sents for (s, e, t) in get_entities(tags)]
        ent_case = Counter(
            "all_lower" if all(case_pattern(w) in ("lower", "no_letter") for w in toks[s:e])
            else ("all_upper" if all(case_pattern(w) in ("upper", "no_letter") for w in toks[s:e])
                  else "has_capital")
            for toks, s, e, t in ents)
        n_ent = max(len(ents), 1)
        sent_has = lambda f: sum(any(f(w) for w in toks) for toks, _ in sents) / len(sents)
        row = {
            "split": split,
            "sentences": len(sents),
            "tokens": len(toks_all),
            "entities": len(ents),
            "entity_tokens": sum(e - s for _, s, e, _ in ents),
            "avg_sent_len": round(len(toks_all) / len(sents), 2),
            "max_sent_len": max(len(t) for t, _ in sents),
            "avg_entity_len": round(sum(e - s for _, s, e, _ in ents) / n_ent, 2),
            "pct_sent_with_entity": round(100 * sum(any(t != "O" for t in tags) for _, tags in sents) / len(sents), 1),
            "pct_entity_all_lower": round(100 * ent_case["all_lower"] / n_ent, 1),
            "pct_entity_all_upper": round(100 * ent_case["all_upper"] / n_ent, 1),
            "pct_sent_with_@user": round(100 * sent_has(lambda w: w.startswith("@") and len(w) > 1), 1),
            "pct_sent_with_#": round(100 * sent_has(lambda w: w.startswith("#")), 1),
            "pct_sent_with_url": round(100 * sent_has(lambda w: lookup_form(w) == "<url>"), 1),
            "pct_sent_with_non_ascii": round(100 * sent_has(lambda w: any(ord(c) > 127 for c in w)), 1),
            "pct_sent_with_elongation": round(100 * sent_has(lambda w: bool(ELONG.search(w)) and w.isalpha()), 1),
            "pct_tokens_all_lower": round(100 * sum(case_pattern(w) == "lower" for w in toks_all) / len(toks_all), 1),
            "bio_violations": sum(bio_violations(tags) for _, tags in sents),
            "unique_entity_strings": len({(" ".join(toks[s:e]).lower(), t) for toks, s, e, t in ents}),
        }
        if split != "train":
            row["pct_tokens_oov_train"] = round(100 * sum(w.lower() not in train_words for w in toks_all) / len(toks_all), 1)
            row["pct_entities_seen_in_train"] = round(
                100 * sum((" ".join(toks[s:e]).lower(), t) in train_ents for toks, s, e, t in ents) / n_ent, 1)
        if emb is not None:
            row["pct_tokens_oov_emb"] = round(100 * sum(lookup_form(w) not in emb for w in toks_all) / len(toks_all), 1)
            ent_toks = [w for toks, s, e, _ in ents for w in toks[s:e]]
            row["pct_entity_tokens_oov_emb"] = round(100 * sum(lookup_form(w) not in emb for w in ent_toks) / max(len(ent_toks), 1), 1)
        rows.append(row)
        c = Counter(t for _, _, _, t in ents)
        for t in TYPES:
            type_rows.append({"split": split, "type": t, "count": c[t], "pct": round(100 * c[t] / n_ent, 1)})

    stats = pd.DataFrame(rows).set_index("split").T
    stats.to_csv(out / "stats.csv")
    types = pd.DataFrame(type_rows)
    types.to_csv(out / "entity_types.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pv = types.pivot(index="type", columns="split", values="pct")[["train", "dev", "test"]]
        ax = pv.plot.bar(figsize=(8, 4), rot=20)
        ax.set_ylabel("% entity trong tập"); ax.set_title("Phân bố loại entity")
        plt.tight_layout(); plt.savefig(out / "entity_types.png", dpi=150); plt.close()
    except Exception as e:  # pragma: no cover
        print("Bỏ qua biểu đồ:", e)

    rng = random.Random(0)
    with open(out / "samples.txt", "w", encoding="utf-8") as f:
        for split in ["train", "dev", "test"]:
            f.write(f"===== {split} =====\n")
            for toks, tags in rng.sample(data[split], min(a.n_samples, len(data[split]))):
                f.write(" ".join(w if t == "O" else f"[{w}|{t}]" for w, t in zip(toks, tags)) + "\n")
            f.write("\n")

    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write("# EDA — WNUT-17\n\n")
        f.write(f"Embedding vocab: {emb_path or 'không có (bỏ qua chỉ số OOV-emb)'}\n\n")
        f.write(stats.to_markdown() + "\n\n## Loại entity\n\n")
        f.write(types.pivot(index="type", columns="split", values="count")[["train", "dev", "test"]].to_markdown() + "\n")
    print(stats.to_string())
    print(f"\nĐã ghi vào {out}")


if __name__ == "__main__":
    main()
