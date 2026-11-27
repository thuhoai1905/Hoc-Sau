"""Đánh giá mức entity (khớp chính xác biên + loại), surface-form F1 kiểu WNUT, và đếm theo nhóm.
Viết lại thuần Python để không phụ thuộc seqeval; quy ước trích entity giống conlleval."""
from collections import Counter, defaultdict

import numpy as np

from common import get_entities, TYPES


def prf(tp, npred, ngold):
    p = tp / npred if npred else 0.0
    r = tp / ngold if ngold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(tokens_list, gold_list, pred_list):
    """Trả dict: precision/recall/f1 tổng, theo loại, và surface-form F1."""
    tp = npred = ngold = 0
    by_type = defaultdict(lambda: [0, 0, 0])  # tp, npred, ngold
    gold_surf, pred_surf = set(), set()
    for toks, g, p in zip(tokens_list, gold_list, pred_list):
        ge, pe = set(get_entities(g)), set(get_entities(p))
        tp += len(ge & pe); npred += len(pe); ngold += len(ge)
        for e in ge:
            by_type[e[2]][2] += 1
            gold_surf.add((" ".join(toks[e[0]:e[1]]), e[2]))
        for e in pe:
            by_type[e[2]][1] += 1
            pred_surf.add((" ".join(toks[e[0]:e[1]]), e[2]))
        for e in ge & pe:
            by_type[e[2]][0] += 1
    P, R, F = prf(tp, npred, ngold)
    sp, sr, sf = prf(len(gold_surf & pred_surf), len(pred_surf), len(gold_surf))
    out = {"precision": P, "recall": R, "f1": F, "tp": tp, "n_pred": npred, "n_gold": ngold,
           "surface_precision": sp, "surface_recall": sr, "surface_f1": sf, "per_type": {}}
    for t in sorted(set(TYPES) | set(by_type)):
        a, b, c = by_type[t]
        tp_, pp, rr = a, b, c
        p_, r_, f_ = prf(tp_, pp, rr)
        out["per_type"][t] = {"precision": p_, "recall": r_, "f1": f_, "n_gold": rr, "n_pred": pp}
    return out


def group_matrices(tokens_list, gold_list, pred_list, index, emb_vocab, group_names):
    """Ma trận theo câu × nhóm: số gold, số dự đoán, số đúng. Dùng cho bootstrap.
    Nhóm của entity dự đoán được tính bằng cùng định nghĩa (theo chuỗi + loại dự đoán).
    Vì khớp chính xác nghĩa là cùng chuỗi + loại, entity đúng luôn thuộc cùng nhóm ở cả hai phía."""
    S, G = len(tokens_list), len(group_names)
    gold = np.zeros((S, G)); pred = np.zeros((S, G)); tp = np.zeros((S, G))
    cache = {}

    def gvec(toks, e):
        key = (tuple(toks[e[0]:e[1]]), e[2])
        if key not in cache:
            g = index.groups(list(key[0]), e[2], emb_vocab)
            cache[key] = np.array([bool(g.get(n, False)) for n in group_names], dtype=float)
        return cache[key]

    for i, (toks, g, p) in enumerate(zip(tokens_list, gold_list, pred_list)):
        ge, pe = set(get_entities(g)), set(get_entities(p))
        for e in ge:
            gold[i] += gvec(toks, e)
        for e in pe:
            pred[i] += gvec(toks, e)
        for e in ge & pe:
            tp[i] += gvec(toks, e)
    return gold, pred, tp


def group_scores(gold, pred, tp, group_names):
    out = {}
    for j, n in enumerate(group_names):
        P, R, F = prf(tp[:, j].sum(), pred[:, j].sum(), gold[:, j].sum())
        out[n] = {"n_gold": int(gold[:, j].sum()), "n_pred": int(pred[:, j].sum()),
                  "precision": P, "recall": R, "f1": F}
    return out
