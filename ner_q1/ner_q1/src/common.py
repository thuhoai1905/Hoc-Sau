"""Hàm dùng chung: đọc/ghi CoNLL, trích entity, chuẩn hóa tra cứu embedding, định nghĩa nhóm entity."""
import os
import re
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Có thể đổi thư mục dữ liệu / đầu ra bằng biến môi trường (run.py dùng cho thí nghiệm resplit)
DATA_DIR = Path(os.environ.get("NERQ1_DATA", ROOT / "data"))
OUT_ROOT = Path(os.environ.get("NERQ1_OUT", ROOT / "outputs"))
DATA_FILES = {
    "train": DATA_DIR / "wnut17train.conll",
    "dev": DATA_DIR / "emerging.dev.conll",
    "test": DATA_DIR / "emerging.test.annotated",
}
TYPES = ["person", "location", "corporation", "group", "creative-work", "product"]
# Bản GloVe đã lọc chỉ giữ các từ xuất hiện trong WNUT-17 (~vài chục MB thay vì ~1 GB).
# Vì lọc theo đúng các từ của dữ liệu, file này cũng dùng làm danh sách từ để xác định OOV.
DEFAULT_EMB = ROOT / "embeddings" / "glove.twitter.27B.100d.wnut.txt"
DEFAULT_EMB_VOCAB = DEFAULT_EMB


# ---------------------------------------------------------------- I/O
def read_conll(path):
    """Trả về list[(tokens, tags)]. Chấp nhận cột phân cách bằng tab (hoặc khoảng trắng)."""
    sents, toks, tags = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                if toks:
                    sents.append((toks, tags))
                    toks, tags = [], []
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                parts = line.split()
            toks.append(parts[0])
            tags.append(parts[-1])
    if toks:
        sents.append((toks, tags))
    return sents


def load_split(name):
    return read_conll(DATA_FILES[name])


def write_pred(path, sents, preds):
    """Ghi file dự đoán: token<TAB>gold<TAB>pred, câu cách nhau bằng dòng trống."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for (toks, gold), pred in zip(sents, preds):
            assert len(toks) == len(pred), "độ dài dự đoán không khớp"
            for w, g, p in zip(toks, gold, pred):
                f.write(f"{w}\t{g}\t{p}\n")
            f.write("\n")


def read_pred(path):
    """Đọc file dự đoán -> list[(tokens, gold, pred)]."""
    out, toks, gold, pred = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if toks:
                    out.append((toks, gold, pred))
                    toks, gold, pred = [], [], []
                continue
            w, g, p = line.split("\t")
            toks.append(w); gold.append(g); pred.append(p)
    if toks:
        out.append((toks, gold, pred))
    return out


# ---------------------------------------------------------------- entity
def get_entities(tags):
    """Trích entity theo quy ước conlleval: list[(start, end_exclusive, type)].
    I-X đứng sau O hoặc sau loại khác được coi là bắt đầu entity mới."""
    ents, start, typ = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        boundary = (t == "O" or t.startswith("B-")
                    or (t.startswith("I-") and t[2:] != typ))
        if boundary:
            if start is not None:
                ents.append((start, i, typ))
            start, typ = None, None
            if t.startswith("B-") or t.startswith("I-"):
                start, typ = i, t[2:]
    return ents


def bio_violations(tags):
    n, prev = 0, "O"
    for t in tags:
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            n += 1
        prev = t
    return n


# ---------------------------------------------------------------- chuẩn hóa tra cứu
URL_RE = re.compile(r"^(https?://|www\.)\S+$", re.I)
NUM_RE = re.compile(r"^[+-]?\d+([.,:/]\d+)*$")


def lookup_form(tok):
    """Dạng dùng để tra word embedding (GloVe Twitter đã hạ chữ thường và có <user>, <url>, <number>).
    CHỈ dùng cho tra bảng embedding; đầu vào ký tự và Transformer giữ nguyên văn bản gốc."""
    t = tok.lower()
    if len(t) > 1 and t.startswith("@"):
        return "<user>"
    if URL_RE.match(t):
        return "<url>"
    if NUM_RE.match(t):
        return "<number>"
    return t


def load_emb_vocab(path):
    """Đọc danh sách từ của bảng embedding (file .vocab.txt một từ/dòng, hoặc file GloVe gốc)."""
    path = Path(path)
    if not path.exists():
        return None
    vocab = set()
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.rstrip("\n").split(" ", 1)[0]
            if w:
                vocab.add(w)
    return vocab


def find_emb_vocab(explicit=None):
    """Tìm file vocab embedding: tham số -> file .vocab -> file GloVe gốc. Trả (path, set) hoặc (None, None)."""
    for p in [explicit, DEFAULT_EMB_VOCAB, DEFAULT_EMB]:
        if p and Path(p).exists():
            return str(p), load_emb_vocab(p)
    return None, None


# ---------------------------------------------------------------- nhóm entity
def norm_surface(tokens, case_sensitive=False):
    s = " ".join(tokens)
    return s if case_sensitive else s.lower()


class TrainIndex:
    """Chỉ mục entity của tập train để gán nhóm seen/unseen/rare/OOV cho entity bất kỳ."""

    def __init__(self, train_sents, case_sensitive=False, ks=(1, 2)):
        self.cs = case_sensitive
        self.ks = tuple(ks)
        self.typed = Counter()      # (surface, type) -> số lần trong train
        self.anytype = Counter()    # surface -> số lần (mọi loại)
        self.ent_tokens = set()     # token (lower) từng nằm trong entity train
        self.wfreq = Counter()      # tần suất token (lower) trong train
        for toks, tags in train_sents:
            for w in toks:
                self.wfreq[w.lower()] += 1
            for s, e, t in get_entities(tags):
                key = norm_surface(toks[s:e], self.cs)
                self.typed[(key, t)] += 1
                self.anytype[key] += 1
                for w in toks[s:e]:
                    self.ent_tokens.add(w.lower())

    def groups(self, span_tokens, typ, emb_vocab=None):
        key = norm_surface(span_tokens, self.cs)
        c = self.typed.get((key, typ), 0)
        g = {"count_train": c, "all": True, "seen": c > 0, "unseen": c == 0}
        for k in self.ks:
            g[f"rare_k{k}"] = 1 <= c <= k
        g["frequent"] = c > max(self.ks)
        g["seen_anytype"] = self.anytype.get(key, 0) > 0
        g["unseen_anytype"] = not g["seen_anytype"]
        g["unseen_partial"] = c == 0 and any(w.lower() in self.ent_tokens for w in span_tokens)
        g["unseen_novel"] = c == 0 and not g["unseen_partial"]
        if emb_vocab is not None:
            oov = any(lookup_form(w) not in emb_vocab for w in span_tokens)
            g["oov_emb"], g["iv_emb"] = oov, not oov
        mf = min(self.wfreq.get(w.lower(), 0) for w in span_tokens)
        g["oov_train"] = mf == 0                 # có token chưa từng thấy trong train
        g["iv_train"] = mf > 0
        g["rarew_1to2"] = 1 <= mf <= 2           # mọi token đã thấy, nhưng có token rất hiếm
        g["freqw_3plus"] = mf >= 3               # mọi token đều thấy >= 3 lần
        return g

    def group_names(self, has_emb):
        names = ["all", "seen", "unseen"] + [f"rare_k{k}" for k in self.ks] + ["frequent"]
        names += ["unseen_partial", "unseen_novel", "seen_anytype", "unseen_anytype"]
        if has_emb:
            names += ["oov_emb", "iv_emb"]
        names += ["oov_train", "iv_train", "rarew_1to2", "freqw_3plus"]
        return names


# ---------------------------------------------------------------- bảo vệ máy
def limit_resources(threads=None, low_priority=True):
    """Giới hạn số luồng CPU của PyTorch và hạ mức ưu tiên tiến trình để máy không quá tải/nóng.
    threads=None -> đọc biến môi trường NERQ1_THREADS (run.py đặt sẵn)."""
    threads = threads or int(os.environ.get("NERQ1_THREADS", "0") or 0)
    if threads > 0:
        for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
            os.environ.setdefault(k, str(threads))
        try:
            import torch
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except ImportError:
            pass
    if low_priority and os.environ.get("NERQ1_LOW_PRIORITY", "1") == "1":
        try:
            if os.name == "nt":
                import ctypes
                k32 = ctypes.windll.kernel32
                k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
            else:
                os.nice(10)
        except Exception:
            pass
    return threads


def epoch_pause():
    """Nghỉ ngắn sau mỗi epoch (giây, theo NERQ1_EPOCH_PAUSE) để CPU hạ nhiệt."""
    import time
    s = float(os.environ.get("NERQ1_EPOCH_PAUSE", "0") or 0)
    if s > 0:
        time.sleep(s)


# ---------------------------------------------------------------- tiện ích
def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_json(obj, path):
    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
