"""Tải GloVe Twitter 27B (Pennington et al., 2014) rồi CHỈ GIỮ các vector của từ có trong WNUT-17.

Tiết kiệm ổ cứng: đọc trực tiếp bên trong file zip (không giải nén ~1 GB ra đĩa), ghi file đã lọc
(~10–20 MB), sau đó xóa file zip (~1.5 GB) trừ khi dùng --keep_zip.
Nếu đã tự tải glove.twitter.27B.zip, đặt vào thư mục embeddings/ rồi chạy lại.

  python src/download_embeddings.py [--dim 100] [--keep_zip]
"""
import argparse
import io
import shutil
import urllib.request
import zipfile

from common import ROOT, DATA_DIR, read_conll, lookup_form

URLS = [
    "https://nlp.stanford.edu/data/glove.twitter.27B.zip",
    "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.twitter.27B.zip",
]
NEED_GB = 2.0


def progress(n, bs, total):
    if total > 0 and n % 400 == 0:
        print(f"\r  {n * bs / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", default="100", choices=["25", "50", "100", "200"])
    ap.add_argument("--keep_zip", action="store_true")
    a = ap.parse_args()

    d = ROOT / "embeddings"; d.mkdir(exist_ok=True)
    out = d / f"glove.twitter.27B.{a.dim}d.wnut.txt"
    if out.exists():
        print("Đã có", out); return
    zp = d / "glove.twitter.27B.zip"

    if not zp.exists():
        free = shutil.disk_usage(d).free / 1e9
        if free < NEED_GB + 1:
            raise SystemExit(f"Ổ đĩa chỉ còn {free:.1f} GB trống; cần ít nhất {NEED_GB + 1:.0f} GB tạm thời. Dừng để tránh đầy ổ.")
        for url in URLS:
            try:
                print("Tải", url, "(~1.5 GB, chỉ một lần)")
                urllib.request.urlretrieve(url, str(zp) + ".part", progress)
                shutil.move(str(zp) + ".part", zp); print(); break
            except Exception as e:
                print("\n  lỗi:", e)
        else:
            raise SystemExit("Không tải được. Hãy tự tải glove.twitter.27B.zip vào thư mục embeddings/ rồi chạy lại.")

    # các dạng tra cứu cần thiết: mọi token của train/dev/test (resplit dùng cùng các câu này)
    needed = set()
    for f in ["wnut17train.conll", "emerging.dev.conll", "emerging.test.annotated"]:
        for toks, _ in read_conll(ROOT / "data" / f):
            needed.update(lookup_form(w) for w in toks)
    print(f"Lọc {len(needed)} dạng từ cần dùng từ GloVe {a.dim}d...")
    n_total = n_keep = 0
    tmp = out.with_suffix(".part")
    with zipfile.ZipFile(zp) as z, z.open(f"glove.twitter.27B.{a.dim}d.txt") as raw, \
            open(tmp, "w", encoding="utf-8") as g:
        for line in io.TextIOWrapper(raw, encoding="utf-8", errors="ignore"):
            n_total += 1
            w = line.split(" ", 1)[0]
            if w in needed:
                g.write(line if line.endswith("\n") else line + "\n"); n_keep += 1
    shutil.move(tmp, out)
    print(f"Giữ {n_keep}/{n_total} vector ({100 * n_keep / max(len(needed), 1):.1f}% dạng từ của dữ liệu có trong GloVe) -> {out}")
    if not a.keep_zip:
        zp.unlink()
        print("Đã xóa file zip để giải phóng ~1.5 GB.")


if __name__ == "__main__":
    main()
