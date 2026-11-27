"""Giai đoạn 5b: phân tích lỗi so sánh hệ thống A (có char) với B (đối chứng).

Đầu ra outputs/errors/<A>_vs_<B>/:
  error_types.csv        số lỗi theo loại (đúng / sai loại / sai biên / bỏ sót / dự đoán thừa) × nhóm
  contrast.csv           mọi entity gold mà đúng một trong hai hệ thống bắt được, kèm đặc trưng bề mặt
  contrast_by_feature.csv  đếm A-đúng-B-sai và B-đúng-A-sai theo từng đặc trưng (giải thích cơ chế)
  spurious_A_only.csv    dự đoán thừa chỉ A mắc (char-level có thể gây hại)
  sample_errors_<sys>.csv  mẫu NGẪU NHIÊN lỗi để gán nhãn nguyên nhân thủ công (cột trống để điền)
"""
import argparse
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from common import (load_split, read_pred, get_entities, TrainIndex, find_emb_vocab, lookup_form, OUT_ROOT)

ELONG = re.compile(r"([a-z])\1\1", re.I)


def surface_feats(toks, s, e, emb):
    span = toks[s:e]
    letters = "".join(c for w in span for c in w if c.isalpha())
    prev = toks[s - 1] if s > 0 else ""
    f = {
        "all_lower": bool(letters) and letters.islower(),
        "all_upper": bool(letters) and letters.isupper() and len(letters) > 1,
        "title_case": all(w[:1].isupper() for w in span if w[:1].isalpha()) and not letters.isupper(),
        "hashtag": prev == "#" or any(w.startswith("#") for w in span),
        "mention": prev == "@" or any(w.startswith("@") for w in span),
        "has_digit": any(c.isdigit() for w in span for c in w),
        "non_ascii": any(ord(c) > 127 for w in span for c in w),
        "elongation": any(ELONG.search(w) for w in span),
        "multi_token": e - s > 1,
    }
    if emb is not None:
        f["has_oov_emb_token"] = any(lookup_form(w) not in emb for w in span)
    return f


def classify(gold_ents, pred_ents):
    """Phân loại từng entity gold: correct / wrong_type / boundary / missed; và entity dự đoán thừa."""
    pset = set(pred_ents)
    out = {}
    for g in gold_ents:
        if g in pset:
            out[g] = "correct"; continue
        ov = [p for p in pred_ents if p[0] < g[1] and g[0] < p[1]]
        if any(p[0] == g[0] and p[1] == g[1] for p in ov):
            out[g] = "wrong_type"
        elif ov:
            out[g] = "boundary"
        else:
            out[g] = "missed"
    spurious = [p for p in pred_ents if not any(p[0] < g[1] and g[0] < p[1] for g in gold_ents)]
    return out, spurious


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="word_char_cnn")
    ap.add_argument("--b", default="word")
    ap.add_argument("--seed", default=None, help="vd seed1; mặc định seed chung đầu tiên")
    ap.add_argument("--n_sample", type=int, default=150)
    ap.add_argument("--emb_vocab", default=None)
    a = ap.parse_args()

    runs = OUT_ROOT / "runs"
    seeds_a = {p.name for p in (runs / a.a).glob("seed*")}
    seeds_b = {p.name for p in (runs / a.b).glob("seed*")}
    common = sorted(seeds_a & seeds_b)
    if not common:
        raise SystemExit(f"Không có seed chung giữa {a.a} và {a.b}")
    seed = a.seed or common[0]
    out = OUT_ROOT / "errors" / f"{a.a}_vs_{a.b}"; out.mkdir(parents=True, exist_ok=True)

    _, emb = find_emb_vocab(a.emb_vocab)
    idx = TrainIndex(load_split("train"))
    PA = read_pred(runs / a.a / seed / "test_pred.tsv")
    PB = read_pred(runs / a.b / seed / "test_pred.tsv")

    rows, spur_rows = [], []
    for i, ((toks, gold, pa), (_, _, pb)) in enumerate(zip(PA, PB)):
        ge = get_entities(gold); ea, eb = get_entities(pa), get_entities(pb)
        ca, sa = classify(ge, ea); cb, sb = classify(ge, eb)
        sent = " ".join(toks)
        for g in ge:
            s, e, t = g
            grp = idx.groups(toks[s:e], t, emb)
            rows.append({"sent_id": i, "text": " ".join(toks[s:e]), "type": t,
                         "A_result": ca[g], "B_result": cb[g],
                         "A_pred": "; ".join(f"{' '.join(toks[x:y])}|{tt}" for x, y, tt in ea if x < e and s < y),
                         "B_pred": "; ".join(f"{' '.join(toks[x:y])}|{tt}" for x, y, tt in eb if x < e and s < y),
                         **{k: v for k, v in grp.items() if k != "all"}, **surface_feats(toks, s, e, emb),
                         "sentence": sent})
        sb_set = set(sb)
        for p in sa:
            if p not in sb_set:
                spur_rows.append({"sent_id": i, "text": " ".join(toks[p[0]:p[1]]), "pred_type": p[2],
                                  **surface_feats(toks, p[0], p[1], emb), "sentence": sent})
    df = pd.DataFrame(rows)

    # 1) loại lỗi × nhóm
    et = []
    for sysname, col in [(a.a, "A_result"), (a.b, "B_result")]:
        for gname in ["all", "unseen_novel", "unseen_partial", "oov_train", "iv_train"] + (["oov_emb", "iv_emb"] if emb is not None else []):
            sub = df if gname == "all" else df[df[gname]]
            c = Counter(sub[col])
            et.append({"system": sysname, "group": gname, "n": len(sub),
                       **{k: c.get(k, 0) for k in ["correct", "wrong_type", "boundary", "missed"]}})
        n_sp = sum(len(classify(get_entities(g), get_entities(p))[1]) for _, g, p in (PA if col == "A_result" else PB))
        et.append({"system": sysname, "group": "spurious_total", "n": n_sp})
    pd.DataFrame(et).to_csv(out / "error_types.csv", index=False)

    # 2) đối chiếu
    con = df[(df.A_result == "correct") != (df.B_result == "correct")].copy()
    con["winner"] = con.A_result.map(lambda r: "A_only" if r == "correct" else "B_only")
    con.to_csv(out / "contrast.csv", index=False)
    feats = [c for c in surface_feats(["x"], 0, 1, emb)] + ["unseen_novel", "oov_train", "type"]
    fb = []
    for f in feats:
        if f == "type":
            for t, sub in con.groupby("type"):
                fb.append({"feature": f"type={t}", "A_only": int((sub.winner == "A_only").sum()),
                           "B_only": int((sub.winner == "B_only").sum()), "n_gold_with_feature": int((df.type == t).sum())})
        else:
            sub = con[con[f].astype(bool)]
            fb.append({"feature": f, "A_only": int((sub.winner == "A_only").sum()),
                       "B_only": int((sub.winner == "B_only").sum()), "n_gold_with_feature": int(df[f].astype(bool).sum())})
    fb = pd.DataFrame(fb); fb["net_A_minus_B"] = fb.A_only - fb.B_only
    fb.sort_values("net_A_minus_B", ascending=False).to_csv(out / "contrast_by_feature.csv", index=False)
    pd.DataFrame(spur_rows).to_csv(out / "spurious_A_only.csv", index=False)

    # 3) mẫu ngẫu nhiên để gán nhãn thủ công (chọn ngẫu nhiên TRƯỚC, chọn ví dụ minh họa SAU)
    rng = random.Random(0)
    for sysname, col in [(a.a, "A_result"), (a.b, "B_result")]:
        err = df[df[col] != "correct"]
        smp = err.sample(n=min(a.n_sample, len(err)), random_state=rng.randint(0, 10**6)).copy()
        smp["nguyen_nhan_thu_cong"] = ""   # vd: chu_thuong, hashtag, sai_chinh_ta, hau_to, ten_nuoc_ngoai, khac
        smp["ghi_chu"] = ""
        smp.to_csv(out / f"sample_errors_{sysname}.csv", index=False)

    print(pd.DataFrame(et).to_string(index=False))
    print("\nĐối chiếu theo đặc trưng (A đúng B sai / B đúng A sai):")
    print(fb.sort_values("net_A_minus_B", ascending=False).to_string(index=False))
    print(f"\nĐã ghi vào {out}")


if __name__ == "__main__":
    main()
