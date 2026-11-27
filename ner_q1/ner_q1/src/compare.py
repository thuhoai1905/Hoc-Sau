"""Giai đoạn 4–5: tổng hợp kết quả mọi mô hình/seed, F1 theo nhóm, Δ so với đối chứng + paired bootstrap,
và kiểm định tương tác (Δ ở nhóm khó − Δ ở nhóm dễ) — đây là phép kiểm định trực tiếp cho Q1.

Đầu ra: outputs/results/{summary.csv, per_group.csv, per_type.csv, per_type_group.csv, delta.csv,
        interaction.csv, *.png}
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from common import (load_split, read_pred, TrainIndex, find_emb_vocab, load_json, OUT_ROOT, TYPES, get_entities)
from metrics import evaluate, group_matrices

# Các cặp so sánh mặc định (A so với B). Cặp nào thiếu kết quả sẽ tự bỏ qua.
DEFAULT_PAIRS = [
    ("word_char_cnn", "word"), ("word_char_lstm", "word"), ("char_cnn_only", "word"),
    ("word_char_cnn", "word_wide"), ("word_char_cnn_case", "word_case"), ("word_case", "word"),
    ("canine", "roberta"), ("byt5", "roberta"), ("canine", "bertweet"), ("byt5", "bertweet"),
    ("bertweet", "roberta"),
]
# (nhóm khó, nhóm dễ): giả thuyết Q1 dự đoán Δ(khó) > Δ(dễ)
CONTRASTS = [
    ("oov_train", "iv_train"), ("oov_emb", "iv_emb"), ("rarew_1to2", "freqw_3plus"),
    ("oov_train", "freqw_3plus"), ("unseen_novel", "unseen_partial"), ("unseen", "seen"),
    ("rare_k2", "frequent"),
]
MAIN_GROUPS = ["all", "seen", "unseen", "unseen_partial", "unseen_novel", "rare_k1", "rare_k2", "frequent",
               "oov_emb", "iv_emb", "oov_train", "iv_train", "rarew_1to2", "freqw_3plus"]


def discover(runs_dir, split):
    runs = defaultdict(dict)
    for p in sorted(Path(runs_dir).glob(f"*/seed*/{split}_pred.tsv")):
        runs[p.parent.parent.name][p.parent.name] = p
    return runs


def boot_stats(W, gold, tp_seeds, pred_seeds):
    """W: (B,S) trọng số bootstrap. gold: (S,G). tp_seeds/pred_seeds: list (S,G).
    Trả recall (B,G) và f1 (B,G) đã lấy trung bình qua seed."""
    g = W @ gold
    rec = np.mean([(W @ tp) for tp in tp_seeds], 0) / np.maximum(g, 1e-9)
    f1s = []
    for tp, pr in zip(tp_seeds, pred_seeds):
        t, p = W @ tp, W @ pr
        P = t / np.maximum(p, 1e-9); R = t / np.maximum(g, 1e-9)
        f1s.append(np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-9), 0))
    return rec, np.mean(f1s, 0)


def holm(pvals):
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p); adj = np.empty(n); run = 0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def ci_p(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return lo, hi, min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(OUT_ROOT / "runs"))
    ap.add_argument("--out", default=str(OUT_ROOT / "results"))
    ap.add_argument("--emb_vocab", default=None)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--pairs", nargs="*", default=None, help="dạng A:B, ví dụ word_char_cnn:word")
    ap.add_argument("--case_sensitive", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    test = load_split("test")
    toks = [t for t, _ in test]; gold_tags = [g for _, g in test]
    _, emb = find_emb_vocab(a.emb_vocab)
    idx = TrainIndex(load_split("train"), case_sensitive=a.case_sensitive)
    names = idx.group_names(emb is not None)
    runs = discover(a.runs, "test")
    if not runs:
        raise SystemExit(f"Không thấy kết quả nào trong {a.runs}")
    # Khi chạy thử (--max_eval), file dự đoán chỉ chứa N câu đầu của test -> so trên đúng N câu đó.
    n_eval = min(len(read_pred(p)) for seeds in runs.values() for p in seeds.values())
    if n_eval < len(test):
        print(f"[!] Dự đoán chỉ có {n_eval}/{len(test)} câu test (chế độ chạy thử) -> chỉ đánh giá trên {n_eval} câu đầu.")
        test = test[:n_eval]
        toks = [t for t, _ in test]; gold_tags = [g for _, g in test]

    summary, per_group, per_type, per_tg = [], [], [], []
    mats = {}
    for model, seeds in runs.items():
        res, tps, preds, gold_m = [], [], [], None
        for sd, path in sorted(seeds.items()):
            rows = read_pred(path)[:len(test)]
            assert [r[0] for r in rows] == toks, f"{path}: token không khớp tập test"
            pred_tags = [r[2] for r in rows]
            r = evaluate(toks, gold_tags, pred_tags)
            mpath = path.parent / "metrics.json"
            r["dev_f1"] = load_json(mpath)["dev"]["f1"] if mpath.exists() else np.nan
            res.append(r)
            gm, pm, tm = group_matrices(toks, gold_tags, pred_tags, idx, emb, names)
            gold_m = gm; tps.append(tm); preds.append(pm)
        mats[model] = (gold_m, tps, preds)
        df = pd.DataFrame([{k: v for k, v in r.items() if k != "per_type"} for r in res])
        summary.append({"model": model, "n_seeds": len(res),
                        **{f"{m}_mean": df[m].mean() for m in ["precision", "recall", "f1", "surface_f1", "dev_f1"]},
                        **{f"{m}_std": df[m].std(ddof=1) if len(df) > 1 else 0 for m in ["precision", "recall", "f1", "surface_f1", "dev_f1"]}})
        for j, n in enumerate(names):
            rec = [tm[:, j].sum() / max(gold_m[:, j].sum(), 1) for tm in tps]
            prec = [tm[:, j].sum() / max(pm[:, j].sum(), 1) for tm, pm in zip(tps, preds)]
            f1 = [2 * p * r / (p + r) if p + r else 0 for p, r in zip(prec, rec)]
            per_group.append({"model": model, "group": n, "n_gold": int(gold_m[:, j].sum()),
                              "recall_mean": np.mean(rec), "recall_std": np.std(rec, ddof=1) if len(rec) > 1 else 0,
                              "precision_mean": np.mean(prec), "f1_mean": np.mean(f1),
                              "f1_std": np.std(f1, ddof=1) if len(f1) > 1 else 0})
        for t in TYPES:
            f = [r["per_type"].get(t, {}).get("f1", 0) for r in res]
            per_type.append({"model": model, "type": t, "f1_mean": np.mean(f), "f1_std": np.std(f, ddof=1) if len(f) > 1 else 0,
                             "n_gold": res[0]["per_type"].get(t, {}).get("n_gold", 0)})

    # recall theo loại × nhóm (dùng file gán nhóm theo entity gold)
    gold_ents = []
    for i, (tk, g) in enumerate(test):
        for s, e, t in get_entities(g):
            gr = idx.groups(tk[s:e], t, emb)
            gold_ents.append((i, s, e, t, gr))
    for model, seeds in runs.items():
        for gname in ["unseen_novel", "unseen_partial", "oov_train", "iv_train"]:
            if gname not in names:
                continue
            for t in TYPES:
                sel = [(i, s, e) for i, s, e, tt, gr in gold_ents if tt == t and gr.get(gname)]
                if not sel:
                    continue
                recs = []
                for sd, path in sorted(seeds.items()):
                    pe = [set(get_entities(r[2])) for r in read_pred(path)]
                    recs.append(np.mean([(s, e, t) in pe[i] for i, s, e in sel]))
                per_tg.append({"model": model, "type": t, "group": gname, "n_gold": len(sel),
                               "recall_mean": np.mean(recs)})

    summary = pd.DataFrame(summary).sort_values("f1_mean", ascending=False)
    summary.to_csv(out / "summary.csv", index=False)
    pg = pd.DataFrame(per_group); pg.to_csv(out / "per_group.csv", index=False)
    pd.DataFrame(per_type).to_csv(out / "per_type.csv", index=False)
    pd.DataFrame(per_tg).to_csv(out / "per_type_group.csv", index=False)

    # ---------------- bootstrap
    rng = np.random.default_rng(12345)
    S = len(test)
    W = rng.multinomial(S, np.full(S, 1 / S), size=a.n_boot).astype(float)
    pairs = [tuple(p.split(":")) for p in a.pairs] if a.pairs else DEFAULT_PAIRS
    pairs = [(x, y) for x, y in pairs if x in mats and y in mats]
    boots = {m: boot_stats(W, *mats[m]) for m in {m for p in pairs for m in p}}
    W0 = np.ones((1, S))
    point = {m: boot_stats(W0, *mats[m]) for m in boots}
    gi = {n: j for j, n in enumerate(names)}

    delta_rows, inter_rows = [], []
    for A, B in pairs:
        rows = []
        for n in names:
            j = gi[n]
            for metric, k in [("recall", 0), ("f1", 1)]:
                d = boots[A][k][:, j] - boots[B][k][:, j]
                obs = point[A][k][0, j] - point[B][k][0, j]
                lo, hi, p = ci_p(d)
                rows.append({"A": A, "B": B, "group": n, "metric": metric, "n_gold": int(mats[A][0][:, j].sum()),
                             "A_score": point[A][k][0, j], "B_score": point[B][k][0, j],
                             "delta": obs, "ci_low": lo, "ci_high": hi, "p": p})
        for metric in ["recall", "f1"]:
            sub = [r for r in rows if r["metric"] == metric and r["group"] != "all"]
            for r, ph in zip(sub, holm([r["p"] for r in sub])):
                r["p_holm"] = ph
        delta_rows += rows
        for hard, easy in CONTRASTS:
            if hard not in gi or easy not in gi:
                continue
            for metric, k in [("recall", 0), ("f1", 1)]:
                dh = boots[A][k][:, gi[hard]] - boots[B][k][:, gi[hard]]
                de = boots[A][k][:, gi[easy]] - boots[B][k][:, gi[easy]]
                obs = ((point[A][k][0, gi[hard]] - point[B][k][0, gi[hard]])
                       - (point[A][k][0, gi[easy]] - point[B][k][0, gi[easy]]))
                lo, hi, p = ci_p(dh - de)
                inter_rows.append({"A": A, "B": B, "hard": hard, "easy": easy, "metric": metric,
                                   "n_hard": int(mats[A][0][:, gi[hard]].sum()), "n_easy": int(mats[A][0][:, gi[easy]].sum()),
                                   "delta_hard": point[A][k][0, gi[hard]] - point[B][k][0, gi[hard]],
                                   "delta_easy": point[A][k][0, gi[easy]] - point[B][k][0, gi[easy]],
                                   "interaction": obs, "ci_low": lo, "ci_high": hi, "p": p})
    delta = pd.DataFrame(delta_rows); delta.to_csv(out / "delta.csv", index=False)
    inter = pd.DataFrame(inter_rows); inter.to_csv(out / "interaction.csv", index=False)

    # ---------------- biểu đồ
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        show = [g for g in MAIN_GROUPS if g in names and g != "all"]
        sub = pg[pg.group.isin(show)]
        models = list(summary.model)
        x = np.arange(len(show)); w = 0.8 / max(len(models), 1)
        fig, ax = plt.subplots(figsize=(max(10, len(show) * 0.9), 4.5))
        for i, m in enumerate(models):
            s = sub[sub.model == m].set_index("group").reindex(show)
            ax.bar(x + i * w, s.recall_mean, w, yerr=s.recall_std, label=m, capsize=2)
        ax.set_xticks(x + w * (len(models) - 1) / 2)
        ax.set_xticklabels([f"{g}\n(n={int(sub[sub.group == g].n_gold.iloc[0])})" for g in show], fontsize=8, rotation=30, ha="right")
        ax.set_ylabel("Recall (TB qua seed, error bar = std)"); ax.legend(fontsize=7, ncol=3)
        ax.set_title("Recall theo nhóm entity (test)")
        plt.tight_layout(); plt.savefig(out / "recall_by_group.png", dpi=150); plt.close()

        for A, B in pairs:
            d = delta[(delta.A == A) & (delta.B == B) & (delta.metric == "recall") & delta.group.isin(show)].set_index("group").reindex(show)
            fig, ax = plt.subplots(figsize=(max(9, len(show) * 0.8), 4))
            ax.bar(range(len(show)), d.delta * 100,
                   yerr=[(d.delta - d.ci_low) * 100, (d.ci_high - d.delta) * 100], capsize=3,
                   color=["tab:green" if lo > 0 else ("tab:red" if hi < 0 else "tab:gray") for lo, hi in zip(d.ci_low, d.ci_high)])
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(range(len(show))); ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(show, d.n_gold.astype(int))], fontsize=8, rotation=30, ha="right")
            ax.set_ylabel("Δ recall (điểm %), CI 95%"); ax.set_title(f"Δ recall: {A} − {B}")
            plt.tight_layout(); plt.savefig(out / f"delta_{A}_vs_{B}.png", dpi=150); plt.close()
    except Exception as e:  # pragma: no cover
        print("Bỏ qua biểu đồ:", e)

    pd.set_option("display.width", 200)
    print(summary[["model", "n_seeds", "f1_mean", "f1_std", "surface_f1_mean", "dev_f1_mean"]].round(4).to_string(index=False))
    if len(inter):
        print("\nTương tác (recall):")
        print(inter[inter.metric == "recall"][["A", "B", "hard", "easy", "delta_hard", "delta_easy", "interaction", "ci_low", "ci_high", "p"]].round(4).to_string(index=False))
    print(f"\nĐã ghi vào {out}")


if __name__ == "__main__":
    main()
