"""Thí nghiệm phụ: tập test WNUT-17 gần như không có entity 'seen' (shared task cố ý loại bỏ),
nên để có nhóm seen đủ lớn ta tách ngẫu nhiên một phần tập train làm test phụ (cùng miền Twitter).
Tạo thư mục data_resplit/ có cùng tên file như data/ để chạy lại toàn bộ pipeline với NERQ1_DATA=data_resplit."""
import argparse
import random
import shutil
from pathlib import Path

from common import read_conll, ROOT


def write_conll(path, sents):
    with open(path, "w", encoding="utf-8") as f:
        for toks, tags in sents:
            for w, t in zip(toks, tags):
                f.write(f"{w}\t{t}\n")
            f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=str(ROOT / "data_resplit"))
    a = ap.parse_args()
    src = ROOT / "data"
    train = read_conll(src / "wnut17train.conll")
    idx = list(range(len(train)))
    random.Random(a.seed).shuffle(idx)
    n_hold = int(len(train) * a.frac)
    hold = set(idx[:n_hold])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    write_conll(out / "wnut17train.conll", [s for i, s in enumerate(train) if i not in hold])
    write_conll(out / "emerging.test.annotated", [s for i, s in enumerate(train) if i in hold])
    shutil.copy(src / "emerging.dev.conll", out / "emerging.dev.conll")
    print(f"train còn {len(train) - n_hold} câu, test phụ (held-out từ train) {n_hold} câu -> {out}")


if __name__ == "__main__":
    main()
