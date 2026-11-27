"""BiLSTM-CRF với tùy chọn biểu diễn ký tự (Char-CNN theo Ma & Hovy 2016, Char-BiLSTM theo Lample et al. 2016)."""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

NEG = -1e4


class CRF(nn.Module):
    """CRF tuyến tính. Có thể khóa các chuyển tiếp BIO không hợp lệ (O -> I-X, B-X -> I-Y, START -> I-X)."""

    def __init__(self, tags, constrain_bio=True):
        super().__init__()
        K = len(tags)
        self.start = nn.Parameter(torch.empty(K).uniform_(-0.1, 0.1))
        self.end = nn.Parameter(torch.empty(K).uniform_(-0.1, 0.1))
        self.trans = nn.Parameter(torch.empty(K, K).uniform_(-0.1, 0.1))  # trans[i, j]: i -> j
        tmask = torch.zeros(K, K)
        smask = torch.zeros(K)
        if constrain_bio:
            for j, tj in enumerate(tags):
                if tj.startswith("I-"):
                    smask[j] = NEG
                    for i, ti in enumerate(tags):
                        if ti[2:] != tj[2:] or ti == "O":
                            tmask[i, j] = NEG
        self.register_buffer("tmask", tmask)
        self.register_buffer("smask", smask)

    def _T(self):
        return self.trans + self.tmask, self.start + self.smask

    def nll(self, em, tags, mask):
        """em: (B,T,K) float; tags: (B,T) long; mask: (B,T) bool, cột 0 luôn True. Trả NLL trung bình."""
        trans, start = self._T()
        B, T, K = em.shape
        # điểm của chuỗi đúng
        score = start[tags[:, 0]] + em[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, T):
            m = mask[:, t].float()
            s = trans[tags[:, t - 1], tags[:, t]] + em[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + s * m
        last = tags.gather(1, (mask.sum(1) - 1).unsqueeze(1)).squeeze(1)
        score = score + self.end[last]
        # hàm phân hoạch
        alpha = start.unsqueeze(0) + em[:, 0]
        for t in range(1, T):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + trans.unsqueeze(0) + em[:, t].unsqueeze(1), dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        logz = torch.logsumexp(alpha + self.end.unsqueeze(0), dim=1)
        return (logz - score).mean()

    @torch.no_grad()
    def decode(self, em, mask):
        trans, start = self._T()
        B, T, K = em.shape
        score = start.unsqueeze(0) + em[:, 0]
        hist = []
        for t in range(1, T):
            s = score.unsqueeze(2) + trans.unsqueeze(0) + em[:, t].unsqueeze(1)
            best, idx = s.max(1)
            score = torch.where(mask[:, t].unsqueeze(1), best, score)
            hist.append(idx)
        score = score + self.end.unsqueeze(0)
        last = score.argmax(1).tolist()
        hist = torch.stack(hist).cpu() if hist else None
        lens = mask.sum(1).tolist()
        out = []
        for b in range(B):
            L = lens[b]
            path = [last[b]]
            for t in range(L - 1, 0, -1):
                path.append(int(hist[t - 1, b, path[-1]]))
            out.append(path[::-1])
        return out


class CharCNN(nn.Module):
    def __init__(self, n_chars, dim=30, filters=50, width=3):
        super().__init__()
        self.emb = nn.Embedding(n_chars, dim, padding_idx=0)
        self.conv = nn.Conv1d(dim, filters, width, padding=width // 2)
        self.out_dim = filters

    def forward(self, chars):  # (N, L)
        x = self.conv(self.emb(chars).transpose(1, 2))  # (N, F, L)
        x = x.masked_fill((chars == 0).unsqueeze(1), NEG)
        return x.max(2).values


class CharLSTM(nn.Module):
    def __init__(self, n_chars, dim=30, hidden=25):
        super().__init__()
        self.emb = nn.Embedding(n_chars, dim, padding_idx=0)
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.out_dim = 2 * hidden

    def forward(self, chars):
        lens = (chars != 0).sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(self.emb(chars), lens, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return torch.cat([h[0], h[1]], dim=1)


class Tagger(nn.Module):
    def __init__(self, n_words, n_chars, tags, word_dim=100, pretrained=None, use_word=True,
                 char="none", char_dim=30, char_out=50, use_case=False, n_case=7, case_dim=10,
                 hidden=200, dropout=0.5, constrain_bio=True):
        super().__init__()
        self.use_word, self.char, self.use_case = use_word, char, use_case
        in_dim = 0
        if use_word:
            self.wemb = nn.Embedding(n_words, word_dim, padding_idx=0)
            if pretrained is not None:
                self.wemb.weight.data.copy_(pretrained)
            in_dim += word_dim
        if char == "cnn":
            self.cenc = CharCNN(n_chars, char_dim, char_out)
            in_dim += self.cenc.out_dim
        elif char == "lstm":
            self.cenc = CharLSTM(n_chars, char_dim, char_out // 2)
            in_dim += self.cenc.out_dim
        if use_case:
            self.case_emb = nn.Embedding(n_case, case_dim, padding_idx=0)
            in_dim += case_dim
        assert in_dim > 0, "mô hình cần ít nhất một loại đầu vào"
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(in_dim, hidden // 2, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(hidden // 2 * 2, len(tags))
        self.crf = CRF(tags, constrain_bio)

    def emissions(self, words, chars, case, mask):
        feats = []
        if self.use_word:
            feats.append(self.wemb(words))
        if self.char != "none":
            B, T, L = chars.shape
            flat = chars[mask]  # (N_thật, L)
            rep = self.cenc(flat)
            full = rep.new_zeros(B, T, rep.size(-1))
            full[mask] = rep
            feats.append(full)
        if self.use_case:
            feats.append(self.case_emb(case))
        x = self.drop(torch.cat(feats, -1))
        lens = mask.sum(1).cpu()
        packed = pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        return self.proj(self.drop(h))

    def loss(self, words, chars, case, tags, mask):
        return self.crf.nll(self.emissions(words, chars, case, mask), tags, mask)

    def predict(self, words, chars, case, mask):
        return self.crf.decode(self.emissions(words, chars, case, mask), mask)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
