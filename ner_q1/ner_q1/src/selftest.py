"""Tự kiểm tra trước khi chạy thật: CRF (so với vét cạn), Tagger học thuộc được batch nhỏ, metrics."""
import itertools

import torch

from models_lstm import CRF, Tagger
from metrics import evaluate
from common import get_entities


def brute(crf, em, mask):
    trans, start = crf._T()
    K = em.shape[-1]
    out_logz, out_best = [], []
    for b in range(em.shape[0]):
        L = int(mask[b].sum())
        scores = {}
        for path in itertools.product(range(K), repeat=L):
            s = start[path[0]] + em[b, 0, path[0]]
            for t in range(1, L):
                s = s + trans[path[t - 1], path[t]] + em[b, t, path[t]]
            scores[path] = s + crf.end[path[-1]]
        v = torch.stack(list(scores.values()))
        out_logz.append(torch.logsumexp(v, 0))
        out_best.append(list(max(scores, key=lambda p: scores[p].item())))
    return out_logz, out_best


def test_crf():
    torch.manual_seed(0)
    tags = ["O", "B-a", "I-a", "B-b"]
    for constrain in [False, True]:
        crf = CRF(tags, constrain_bio=constrain)
        em = torch.randn(3, 4, len(tags))
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
        y = torch.tensor([[0, 1, 2, 0], [3, 0, 0, 0], [1, 0, 0, 0]])
        logz, best = brute(crf, em, mask)
        # điểm chuỗi y bằng vét cạn
        trans, start = crf._T()
        gold = []
        for b in range(3):
            L = int(mask[b].sum()); p = y[b, :L].tolist()
            s = start[p[0]] + em[b, 0, p[0]]
            for t in range(1, L):
                s = s + trans[p[t - 1], p[t]] + em[b, t, p[t]]
            gold.append(s + crf.end[p[-1]])
        ref = torch.stack([lz - g for lz, g in zip(logz, gold)]).mean()
        got = crf.nll(em, y, mask)
        assert torch.allclose(ref, got, atol=1e-4), (ref, got)
        assert crf.decode(em, mask) == best, (crf.decode(em, mask), best)
    print("CRF: OK (khớp vét cạn)")


def test_overfit():
    torch.manual_seed(0)
    tags = ["O", "B-x", "I-x"]
    for char in ["none", "cnn", "lstm"]:
        m = Tagger(20, 10, tags, word_dim=16, char=char, char_dim=8, char_out=8, use_case=True, hidden=32, dropout=0.0)
        W = torch.randint(2, 20, (4, 6)); C = torch.randint(1, 10, (4, 6, 5)); K = torch.randint(1, 7, (4, 6))
        M = torch.ones(4, 6, dtype=torch.bool); M[1, 4:] = False; M[3, 2:] = False
        Y = torch.tensor([[0, 1, 2, 0, 1, 0], [1, 2, 2, 0, 0, 0], [0, 0, 1, 0, 0, 1], [1, 0, 0, 0, 0, 0]])
        opt = torch.optim.Adam(m.parameters(), lr=0.05)
        for _ in range(150):
            loss = m.loss(W, C, K, Y, M); opt.zero_grad(); loss.backward(); opt.step()
        pred = m.predict(W, C, K, M)
        ok = all(pred[b] == Y[b, :int(M[b].sum())].tolist() for b in range(4))
        assert ok, f"Tagger({char}) không học thuộc được batch nhỏ"
    print("Tagger: OK (học thuộc batch nhỏ với none/cnn/lstm)")


def test_metrics():
    toks = [["a", "b", "c", "d"]]
    gold = [["B-x", "I-x", "O", "B-y"]]
    pred = [["B-x", "I-x", "O", "B-x"]]
    r = evaluate(toks, gold, pred)
    assert abs(r["f1"] - 0.5) < 1e-9 and r["tp"] == 1
    assert get_entities(["I-x", "I-x", "B-x", "I-y"]) == [(0, 2, "x"), (2, 3, "x"), (3, 4, "y")]
    print("Metrics: OK")


if __name__ == "__main__":
    test_metrics()
    test_crf()
    test_overfit()
    print("Tất cả kiểm tra đều qua.")
