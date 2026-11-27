"""Giai đoạn 3–4 (nhánh Transformer): fine-tune encoder + lớp phân loại token.
Hỗ trợ ba kiểu tách đầu vào:
  subword : BERTweet, RoBERTa, BERT... (nhãn gán cho subword đầu tiên của mỗi từ)
  canine  : google/canine-s, google/canine-c (mức ký tự Unicode, nhãn ở ký tự đầu của từ)
  byt5    : google/byt5-small (chỉ dùng encoder, mức byte UTF-8, nhãn ở byte đầu của từ)
Từ bị cắt do vượt độ dài tối đa được gán 'O' (số lượng được ghi vào metrics.json).

Ví dụ:
  python src/train_tf.py --model bertweet --seed 1
  python src/train_tf.py --model byt5 --seed 1 --batch 8
"""
import argparse
import copy
import csv
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from common import load_split, set_seed, save_json, write_pred, limit_resources, epoch_pause, OUT_ROOT, DATA_DIR
from metrics import evaluate

ALIASES = {
    "bertweet": ("vinai/bertweet-base", "subword"),
    "roberta": ("roberta-base", "subword"),
    "bert": ("bert-base-cased", "subword"),
    "canine": ("google/canine-s", "canine"),
    "canine_c": ("google/canine-c", "canine"),
    "byt5": ("google/byt5-small", "byt5"),
}


class Encoder:
    """Biến câu (list từ) thành ids + vị trí đại diện của từng từ."""

    def __init__(self, name, kind, max_len):
        self.kind, self.max_len = kind, max_len
        if kind == "subword":
            from transformers import AutoTokenizer
            kw = {}
            if "bertweet" in name:
                kw["normalization"] = True
            if any(k in name for k in ["roberta", "bertweet", "gpt2", "bart"]):
                kw["add_prefix_space"] = True
            try:
                self.tok = AutoTokenizer.from_pretrained(name, **kw)
            except Exception:
                kw.pop("normalization", None)  # cần gói 'emoji' cho normalization của BERTweet
                self.tok = AutoTokenizer.from_pretrained(name, **kw)
            mml = getattr(self.tok, "model_max_length", 512) or 512
            self.max_len = min(max_len, mml if mml < 10000 else 512)
            self.pad_id = self.tok.pad_token_id
        elif kind == "canine":
            self.pad_id = 0
        elif kind == "byt5":
            self.pad_id = 0
        else:
            raise ValueError(kind)

    def encode(self, words):
        """Trả (ids, first_pos) với first_pos[i] = vị trí token đại diện cho từ i, hoặc -1 nếu bị cắt."""
        first = [-1] * len(words)
        if self.kind == "subword":
            t = self.tok
            if t.is_fast:
                enc = t(words, is_split_into_words=True, truncation=True, max_length=self.max_len)
                ids = enc["input_ids"]
                for pos, wid in enumerate(enc.word_ids()):
                    if wid is not None and first[wid] == -1:
                        first[wid] = pos
                return ids, first
            ids = [t.cls_token_id]
            for i, w in enumerate(words):
                pieces = t.tokenize(w) or [t.unk_token]
                pid = t.convert_tokens_to_ids(pieces)
                if len(ids) + len(pid) + 1 > self.max_len:
                    break
                first[i] = len(ids); ids += pid
            return ids + [t.sep_token_id], first
        if self.kind == "canine":
            CLS, SEP = 0xE000, 0xE001
            ids = [CLS]
            for i, w in enumerate(words):
                piece = ([32] if i else []) + [ord(c) for c in w]
                if len(ids) + len(piece) + 1 > self.max_len:
                    break
                first[i] = len(ids) + (1 if i else 0); ids += piece
            return ids + [SEP], first
        # byt5: id = byte + 3; eos = 1
        ids = []
        for i, w in enumerate(words):
            piece = ([32 + 3] if i else []) + [b + 3 for b in w.encode("utf-8")]
            if len(ids) + len(piece) + 1 > self.max_len:
                break
            first[i] = len(ids) + (1 if i else 0); ids += piece
        return ids + [1], first


class TokenClassifier(nn.Module):
    def __init__(self, name, kind, n_labels, dropout=0.1):
        super().__init__()
        if kind == "byt5":
            from transformers import T5EncoderModel
            self.enc = T5EncoderModel.from_pretrained(name)
            dim = self.enc.config.d_model
        else:
            from transformers import AutoModel
            self.enc = AutoModel.from_pretrained(name)
            dim = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(dim, n_labels)

    def forward(self, ids, att):
        h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        return self.head(self.drop(h))


def make_batch(items, pad_id, device, multiple=1):
    T = max(len(ids) for ids, _, _ in items)
    T = ((T + multiple - 1) // multiple) * multiple
    B = len(items)
    I = torch.full((B, T), pad_id, dtype=torch.long); A = torch.zeros(B, T, dtype=torch.long)
    Y = torch.full((B, T), -100, dtype=torch.long)
    for b, (ids, first, labs) in enumerate(items):
        I[b, :len(ids)] = torch.tensor(ids); A[b, :len(ids)] = 1
        for p, l in zip(first, labs):
            if p >= 0:
                Y[b, p] = l
    return I.to(device), A.to(device), Y.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="bí danh (" + ", ".join(ALIASES) + ") hoặc tên HF")
    ap.add_argument("--kind", default=None, choices=[None, "subword", "canine", "byt5"])
    ap.add_argument("--name", default=None, help="tên thư mục kết quả (mặc định = --model)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None, help="mặc định 3e-5 (byt5: 1e-4)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=None, help="mặc định: subword 256, canine 1024, byt5 1024")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--amp", choices=["auto", "none", "bf16", "fp16"], default="auto")
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--max_eval", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    limit_resources()
    from transformers import get_linear_schedule_with_warmup

    name, kind = ALIASES.get(args.model, (args.model, args.kind or "subword"))
    kind = args.kind or kind
    max_len = args.max_len or (256 if kind == "subword" else 1024)
    lr = args.lr or (1e-4 if kind == "byt5" else 3e-5)
    set_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    amp = args.amp
    if amp == "auto":
        if device.type != "cuda":
            amp = "none"
        elif torch.cuda.is_bf16_supported():
            amp = "bf16"
        else:  # vd GPU T4 trên Kaggle/Colab: fp16 (trừ ByT5)
            amp = "fp16" if kind != "byt5" else "none"
    if kind == "byt5" and amp == "fp16":
        print("[!] ByT5 không ổn định với fp16 -> chuyển sang none"); amp = "none"
    out = Path(args.out or OUT_ROOT / "runs" / (args.name or args.model.replace("/", "_")) / f"seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {name} ({kind}) seed={args.seed} device={device} amp={amp} data={DATA_DIR} -> {out}")

    train, dev, test = load_split("train"), load_split("dev"), load_split("test")
    if args.max_train:
        train = train[:args.max_train]
    if args.max_eval:
        dev, test = dev[:args.max_eval], test[:args.max_eval]
    labels = ["O"] + sorted({t for s in (train, dev, test) for _, tg in s for t in tg} - {"O"})
    l2i = {l: i for i, l in enumerate(labels)}

    enc = Encoder(name, kind, max_len)
    mult = 4 if kind == "canine" else 1

    def prep(sents):
        items, n_trunc = [], 0
        for toks, tags in sents:
            ids, first = enc.encode(toks)
            n_trunc += sum(p < 0 for p in first)
            items.append((ids, first, [l2i.get(t, 0) for t in tags]))
        return items, n_trunc

    tr, _ = prep(train); dv, dv_tr = prep(dev); te, te_tr = prep(test)
    print(f"Từ bị cắt do quá dài: dev={dv_tr}, test={te_tr} (gán 'O')")

    model = TokenClassifier(name, kind, len(labels)).to(device)
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight", "layernorm.weight"]
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=lr)
    steps = (len(tr) + args.batch - 1) // args.batch // args.grad_accum * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), max(steps, 1))
    scaler = None
    if amp == "fp16":
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    lossf = nn.CrossEntropyLoss(ignore_index=-100)

    def run_predict(items):
        model.eval(); preds = []
        with torch.no_grad():
            for i in range(0, len(items), args.batch * 2):
                chunk = items[i:i + args.batch * 2]
                I, A, _ = make_batch(chunk, enc.pad_id, device, mult)
                with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                    logits = model(I, A)
                am = logits.float().argmax(-1).cpu()
                for b, (_, first, labs) in enumerate(chunk):
                    preds.append([labels[int(am[b, p])] if p >= 0 else "O" for p in first])
        return preds

    best, best_state, best_ep, bad, log = -1, None, 0, 0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(tr))); random.shuffle(order)
        tot = 0.0
        for k, i in enumerate(range(0, len(order), args.batch)):
            I, A, Y = make_batch([tr[j] for j in order[i:i + args.batch]], enc.pad_id, device, mult)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(I, A)
            loss = lossf(logits.float().view(-1, len(labels)), Y.view(-1)) / args.grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            if (k + 1) % args.grad_accum == 0:
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                sched.step(); opt.zero_grad()
            tot += loss.item()
        dev_res = evaluate([t for t, _ in dev], [g for _, g in dev], run_predict(dv))
        log.append({"epoch": ep, "loss": round(tot, 3), "dev_f1": round(dev_res["f1"], 4), "time": round(time.time() - t0, 1)})
        print(f"epoch {ep:2d} loss={tot:8.2f} dev_f1={dev_res['f1']:.4f} ({time.time() - t0:.0f}s)")
        if dev_res["f1"] > best:
            best, best_ep, bad = dev_res["f1"], ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("Dừng sớm."); break
        epoch_pause()

    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    res = {"variant": args.name or args.model, "hf_name": name, "kind": kind, "seed": args.seed, "best_epoch": best_ep,
           "n_params": n_params, "truncated_words": {"dev": dv_tr, "test": te_tr},
           "train_time_s": round(time.time() - t0, 1), "config": {**vars(args), "lr": lr, "max_len": enc.max_len, "amp": amp}}
    for split, sents, items in [("dev", dev, dv), ("test", test, te)]:
        pred = run_predict(items)
        write_pred(out / f"{split}_pred.tsv", sents, pred)
        res[split] = evaluate([t for t, _ in sents], [g for _, g in sents], pred)
    save_json(res, out / "metrics.json")
    with open(out / "train_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    print(f"XONG: dev F1={res['dev']['f1']:.4f} test F1={res['test']['f1']:.4f} (epoch {best_ep})")


if __name__ == "__main__":
    main()
