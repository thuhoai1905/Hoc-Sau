"""Giai đoạn 2: gán nhóm (seen / unseen / rare / OOV ...) cho từng entity gold của dev và test.
Đầu ra: outputs/groups/{dev,test}_entities.csv, sizes.csv, sizes_by_type.csv, sensitivity.csv, config.json"""
import argparse
from pathlib import Path

import pandas as pd

from common import (load_split, get_entities, TrainIndex, find_emb_vocab, save_json, ROOT, OUT_ROOT)

DEFS = {
    "seen": "chuỗi entity (cùng loại) đã xuất hiện trong train",
    "unseen": "chưa xuất hiện trong train với cùng loại",
    "rare_kK": "xuất hiện trong train từ 1 đến K lần (cùng loại)",
    "frequent": "xuất hiện trong train nhiều hơn max(K) lần",
    "unseen_partial": "unseen nhưng có ít nhất một token từng nằm trong entity train",
    "unseen_novel": "unseen và không token nào từng nằm trong entity train",
    "seen_anytype / unseen_anytype": "như seen/unseen nhưng bỏ qua loại entity",
    "oov_emb / iv_emb": "entity có ít nhất một token không có trong bảng word embedding (sau chuẩn hóa tra cứu)",
    "oov_train / iv_train": "entity có ít nhất một token không có trong từ vựng train",
    "rarew_1to2": "mọi token đã thấy trong train, nhưng token hiếm nhất chỉ xuất hiện 1-2 lần",
    "freqw_3plus": "mọi token của entity đều xuất hiện >= 3 lần trong train",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_ROOT / "groups"))
    ap.add_argument("--emb_vocab", default=None)
    ap.add_argument("--case_sensitive", action="store_true", help="so khớp phân biệt hoa thường (mặc định: không)")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    emb_path, emb = find_emb_vocab(a.emb_vocab)
    if emb is None:
        print("[!] Không tìm thấy embedding vocab -> bỏ nhóm oov_emb/iv_emb. Chạy scripts tải embedding rồi chạy lại.")
    train = load_split("train")
    idx = TrainIndex(train, case_sensitive=a.case_sensitive, ks=a.ks)
    names = idx.group_names(emb is not None)

    size_rows, type_rows = [], []
    for split in ["dev", "test"]:
        rows = []
        for sid, (toks, tags) in enumerate(load_split(split)):
            for s, e, t in get_entities(tags):
                g = idx.groups(toks[s:e], t, emb)
                rows.append({"split": split, "sent_id": sid, "start": s, "end": e, "type": t,
                             "text": " ".join(toks[s:e]), **g})
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{split}_entities.csv", index=False)
        for n in names:
            size_rows.append({"split": split, "group": n, "n": int(df[n].sum()),
                              "pct": round(100 * df[n].mean(), 1)})
        for t, sub in df.groupby("type"):
            for n in ["all", "seen", "unseen", "unseen_novel", "oov_train", "freqw_3plus"] + (["oov_emb"] if emb is not None else []):
                type_rows.append({"split": split, "type": t, "group": n, "n": int(sub[n].sum())})

    sizes = pd.DataFrame(size_rows).pivot(index="group", columns="split", values="n").loc[names]
    sizes.to_csv(out / "sizes.csv")
    bytype = pd.DataFrame(type_rows).pivot_table(index="type", columns=["split", "group"], values="n")
    bytype.to_csv(out / "sizes_by_type.csv")

    # độ nhạy với định nghĩa: số entity unseen ở test theo từng cách so khớp
    test = load_split("test")
    sens = []
    for cs in [False, True]:
        ix = TrainIndex(train, case_sensitive=cs, ks=a.ks)
        cnt = {"typed_unseen": 0, "anytype_unseen": 0, "total": 0}
        for toks, tags in test:
            for s, e, t in get_entities(tags):
                g = ix.groups(toks[s:e], t, None)
                cnt["total"] += 1
                cnt["typed_unseen"] += g["unseen"]
                cnt["anytype_unseen"] += g["unseen_anytype"]
        sens.append({"case_sensitive": cs, **cnt})
    pd.DataFrame(sens).to_csv(out / "sensitivity.csv", index=False)

    save_json({"case_sensitive": a.case_sensitive, "ks": a.ks, "emb_vocab": emb_path,
               "groups": names, "definitions": DEFS}, out / "config.json")
    print("Kích thước nhóm:\n", sizes.to_string())
    print("\nĐộ nhạy định nghĩa (test):\n", pd.DataFrame(sens).to_string(index=False))
    small = sizes[sizes["test"] < 100].index.tolist()
    if small:
        print(f"\n[!] Nhóm có < 100 entity ở test (khoảng tin cậy sẽ rộng): {small}")
    print(f"Đã ghi vào {out}")


if __name__ == "__main__":
    main()
