"""Giai đoạn 3–4 (nhánh BiLSTM-CRF): huấn luyện một biến thể với một seed, chọn epoch theo F1 dev,
lưu dự đoán dev/test và metrics.

Ví dụ:
  python src/train_lstm.py --variant word --seed 1
  python src/train_lstm.py --variant word_char_cnn --seed 1
"""
import argparse
import copy
import csv
import hashlib
import pickle
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from common import (load_split, lookup_form, set_seed, save_json, write_pred, limit_resources, epoch_pause,
                    DEFAULT_EMB, OUT_ROOT, DATA_DIR)
from metrics import evaluate
from models_lstm import Tagger, count_params

VARIANTS = {
    # tên: cấu hình. Mọi siêu tham số khác giữ nguyên giữa các biến thể.
    "word":               dict(use_word=True,  char="none", use_case=False),   # baseline
    "word_char_cnn":      dict(use_word=True,  char="cnn",  use_case=False),   # biến thể chính
    "word_char_lstm":     dict(use_word=True,  char="lstm", use_case=False),
    "char_cnn_only":      dict(use_word=False, char="cnn",  use_case=False),   # ablation: bỏ word
    "word_case":          dict(use_word=True,  char="none", use_case=True),    # đối chứng cho đặc trưng hoa/thường
    "word_char_cnn_case": dict(use_word=True,  char="cnn",  use_case=True),
    "word_wide":          dict(use_word=True,  char="none", use_case=False, match="word_char_cnn"),  # đối chứng cùng số tham số
}


def case_id(w):
    letters = [c for c in w if c.isalpha()]
    if not letters:
        return 4 if any(c.isdigit() for c in w) else 6
    if any(c.isdigit() for c in w):
        return 5
    if all(c.islower() for c in letters):
        return 1
    if all(c.isupper() for c in letters):
        return 2
    if letters[0].isupper() and all(c.islower() for c in letters[1:]):
        return 3
    return 6


def load_pretrained(path, needed, cache_dir):
    """Đọc vector GloVe cho các từ cần dùng; lưu cache để lần sau nhanh."""
    path = Path(path)
    if not path.exists():
        return None, None
    key = hashlib.md5((str(path) + str(len(needed)) + str(sorted(needed)[:50])).encode()).hexdigest()[:10]
    cache = Path(cache_dir) / f"emb_{path.stem}_{key}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            vecs = pickle.load(f)
    else:
        print(f"Đọc embedding từ {path} (lần đầu có thể mất 1–2 phút)...")
        vecs = {}
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                w, rest = line.rstrip("\n").split(" ", 1)
                if w in needed:
                    vecs[w] = np.asarray(rest.split(" "), dtype=np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(vecs, f)
    dim = len(next(iter(vecs.values()))) if vecs else None
    return vecs, dim


def lstm_params(d_in, hidden, n_tags):
    h = hidden // 2
    return 2 * 4 * (h * d_in + h * h + 2 * h) + (2 * h) * n_tags + n_tags


class Data:
    def __init__(self, args):
        self.train = load_split("train")
        if args.max_train:
            self.train = self.train[:args.max_train]
        self.dev, self.test = load_split("dev"), load_split("test")
        if args.max_eval:
            self.dev, self.test = self.dev[:args.max_eval], self.test[:args.max_eval]
        all_forms = {lookup_form(w) for s in (self.train, self.dev, self.test) for toks, _ in s for w in toks}
        self.vecs, dim = load_pretrained(args.emb, all_forms, OUT_ROOT / "cache") if args.emb else (None, None)
        if self.vecs is None:
            print("[!] Không có word embedding pretrained -> khởi tạo ngẫu nhiên (kết quả sẽ thấp hơn bài báo).")
            self.vecs = {}
        self.word_dim = dim or args.word_dim
        tf = Counter(lookup_form(w) for toks, _ in self.train for w in toks)
        self.w2i = {"<pad>": 0, "<unk>": 1}
        for w in sorted(tf):
            self.w2i.setdefault(w, len(self.w2i))
        for w in sorted(all_forms):
            if w in self.vecs:
                self.w2i.setdefault(w, len(self.w2i))
        self.singletons = {self.w2i[w] for w, c in tf.items() if c == 1 and w not in self.vecs}
        cf = Counter(c for toks, _ in self.train for w in toks for c in w)
        self.c2i = {"<pad>": 0, "<unk>": 1}
        for c in sorted(cf):
            self.c2i[c] = len(self.c2i)
        tags = sorted({t for _, tags in self.train for t in tags} | {t for s in (self.dev, self.test) for _, tg in s for t in tg})
        self.tags = ["O"] + [t for t in tags if t != "O"]
        self.t2i = {t: i for i, t in enumerate(self.tags)}
        self.max_char = args.max_char_len
        # ma trận khởi tạo
        scale = np.sqrt(3.0 / self.word_dim)
        M = np.random.uniform(-scale, scale, (len(self.w2i), self.word_dim)).astype(np.float32)
        M[0] = 0
        n_pre = 0
        for w, i in self.w2i.items():
            if w in self.vecs:
                M[i] = self.vecs[w]; n_pre += 1
        self.matrix = torch.from_numpy(M)
        print(f"vocab từ={len(self.w2i)} (pretrained {n_pre}), ký tự={len(self.c2i)}, nhãn={len(self.tags)}")

    def batch(self, sents, device, unk_p=0.0):
        B, T = len(sents), max(len(t) for t, _ in sents)
        L = min(self.max_char, max(len(w) for t, _ in sents for w in t))
        W = torch.zeros(B, T, dtype=torch.long); C = torch.zeros(B, T, max(L, 1), dtype=torch.long)
        K = torch.zeros(B, T, dtype=torch.long); Y = torch.zeros(B, T, dtype=torch.long)
        M = torch.zeros(B, T, dtype=torch.bool)
        for b, (toks, tags) in enumerate(sents):
            for t, (w, tag) in enumerate(zip(toks, tags)):
                wi = self.w2i.get(lookup_form(w), 1)
                if unk_p and wi in self.singletons and random.random() < unk_p:
                    wi = 1
                W[b, t] = wi
                for j, c in enumerate(w[:L]):
                    C[b, t, j] = self.c2i.get(c, 1)
                K[b, t] = case_id(w)
                Y[b, t] = self.t2i.get(tag, 0)
                M[b, t] = True
        return [x.to(device) for x in (W, C, K, Y, M)]


def predict(model, data, sents, device, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(sents), bs):
            W, C, K, _, M = data.batch(sents[i:i + bs], device)
            for path in model.predict(W, C, K, M):
                out.append([data.tags[j] for j in path])
    return out


def build(data, cfg, args, hidden=None):
    return Tagger(len(data.w2i), len(data.c2i), data.tags, word_dim=data.word_dim,
                  pretrained=data.matrix if cfg["use_word"] else None, use_word=cfg["use_word"],
                  char=cfg["char"], char_dim=args.char_dim, char_out=args.char_out, use_case=cfg["use_case"],
                  hidden=hidden or args.hidden, dropout=args.dropout, constrain_bio=not args.no_bio_constraint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--emb", default=str(DEFAULT_EMB), help="file GloVe; để trống '' nếu không dùng")
    ap.add_argument("--word_dim", type=int, default=100, help="chỉ dùng khi không có embedding")
    ap.add_argument("--char_dim", type=int, default=30)
    ap.add_argument("--char_out", type=int, default=50)
    ap.add_argument("--max_char_len", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=200, help="tổng hai chiều của BiLSTM")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--unk_replace", type=float, default=0.5, help="xác suất thay từ singleton bằng UNK khi train")
    ap.add_argument("--optim", choices=["adam", "sgd"], default="adam")
    ap.add_argument("--lr", type=float, default=None, help="mặc định: adam 1e-3, sgd 0.015")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--no_bio_constraint", action="store_true")
    ap.add_argument("--max_train", type=int, default=0, help="chỉ để chạy thử nhanh")
    ap.add_argument("--max_eval", type=int, default=0, help="chỉ để chạy thử nhanh")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="số luồng CPU tối đa (0 = theo NERQ1_THREADS)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    nthreads = limit_resources(args.threads)
    set_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    out = Path(args.out or OUT_ROOT / "runs" / args.variant / f"seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {args.variant} seed={args.seed} device={device} threads={nthreads or 'mặc định'} data={DATA_DIR} -> {out}")

    data = Data(args)
    cfg = dict(VARIANTS[args.variant])
    hidden = args.hidden
    if "match" in cfg:  # đối chứng cùng số tham số: tăng hidden của baseline cho bằng mô hình có char
        target = count_params(build(data, VARIANTS[cfg["match"]], args))
        base = count_params(build(data, cfg, args))
        d_in = data.word_dim
        fixed = base - lstm_params(d_in, args.hidden, len(data.tags))
        hidden = min(range(args.hidden, 4 * args.hidden, 2),
                     key=lambda h: abs(fixed + lstm_params(d_in, h, len(data.tags)) - target))
        print(f"word_wide: hidden={hidden} để khớp {target} tham số")
    set_seed(args.seed)
    model = build(data, cfg, args, hidden).to(device)
    n_params = count_params(model)
    print(f"Số tham số huấn luyện: {n_params:,}")

    lr = args.lr or (1e-3 if args.optim == "adam" else 0.015)
    opt = (torch.optim.Adam(model.parameters(), lr=lr) if args.optim == "adam"
           else torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9))
    dev_tok = [t for t, _ in data.dev]; dev_gold = [g for _, g in data.dev]

    best, best_state, best_ep, bad, log = -1, None, 0, 0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        if args.optim == "sgd":
            for g in opt.param_groups:
                g["lr"] = lr / (1 + 0.05 * (ep - 1))
        model.train()
        order = list(range(len(data.train))); random.shuffle(order)
        tot = 0.0
        for i in range(0, len(order), args.batch):
            W, C, K, Y, M = data.batch([data.train[j] for j in order[i:i + args.batch]], device, args.unk_replace)
            loss = model.loss(W, C, K, Y, M)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step(); tot += loss.item()
        dev = evaluate(dev_tok, dev_gold, predict(model, data, data.dev, device))
        log.append({"epoch": ep, "loss": round(tot, 3), "dev_f1": round(dev["f1"], 4), "time": round(time.time() - t0, 1)})
        print(f"epoch {ep:3d} loss={tot:9.2f} dev_f1={dev['f1']:.4f} ({time.time() - t0:.0f}s)")
        if dev["f1"] > best:
            best, best_ep, bad = dev["f1"], ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                print("Dừng sớm.")
                break
        epoch_pause()

    model.load_state_dict(best_state)
    res = {"variant": args.variant, "seed": args.seed, "best_epoch": best_ep, "n_params": n_params,
           "hidden": hidden, "train_time_s": round(time.time() - t0, 1), "config": vars(args)}
    for split, sents in [("dev", data.dev), ("test", data.test)]:
        pred = predict(model, data, sents, device)
        write_pred(out / f"{split}_pred.tsv", sents, pred)
        res[split] = evaluate([t for t, _ in sents], [g for _, g in sents], pred)
    save_json(res, out / "metrics.json")
    with open(out / "train_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    print(f"XONG: dev F1={res['dev']['f1']:.4f} test F1={res['test']['f1']:.4f} (epoch {best_ep})")


if __name__ == "__main__":
    main()
