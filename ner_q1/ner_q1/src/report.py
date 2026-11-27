"""Giai đoạn 6: ghép bảng/biểu đồ thành bản nháp báo cáo outputs/report_draft.md.
Phần diễn giải tự động chỉ là gợi ý dựa trên CI/p-value; cần đọc lại và viết kết luận cuối cùng."""
from pathlib import Path

import pandas as pd

from common import OUT_ROOT, ROOT


def md(df, floatfmt=".4f"):
    return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else "_(không có dữ liệu)_"


def verdict(row):
    if row["ci_low"] > 0:
        return "ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0)"
    if row["ci_high"] < 0:
        return "NGƯỢC giả thuyết (Δ ở nhóm dễ lớn hơn, CI không chứa 0)"
    return "không đủ bằng chứng (CI chứa 0)"


def section(root, title):
    res = root / "results"
    if not (res / "summary.csv").exists():
        return f"\n## {title}\n\n_Chưa có kết quả trong {res}._\n"
    s = [f"\n## {title}\n"]
    summ = pd.read_csv(res / "summary.csv")
    cols = ["model", "n_seeds", "precision_mean", "recall_mean", "f1_mean", "f1_std", "surface_f1_mean", "dev_f1_mean"]
    s.append("### Kết quả tổng (test, trung bình qua seed)\n\n" + md(summ[cols]) + "\n")
    pg = pd.read_csv(res / "per_group.csv")
    piv = pg.pivot(index="group", columns="model", values="recall_mean")
    n = pg.drop_duplicates("group").set_index("group")["n_gold"]
    piv.insert(0, "n_gold", n)
    s.append("### Recall theo nhóm\n\n" + piv.reset_index().to_markdown(index=False, floatfmt=".3f") + "\n")
    s.append("![recall](results/recall_by_group.png)\n" if root == OUT_ROOT else "")
    inter_p = res / "interaction.csv"
    if inter_p.exists() and inter_p.stat().st_size > 10:
        it = pd.read_csv(inter_p)
        it = it[it.metric == "recall"].copy()
        if len(it):
            it["diễn giải"] = it.apply(verdict, axis=1)
            s.append("### Kiểm định chính cho Q1: tương tác Δ(khó) − Δ(dễ), recall, bootstrap 95%\n\n"
                     + md(it[["A", "B", "hard", "easy", "n_hard", "n_easy", "delta_hard", "delta_easy",
                              "interaction", "ci_low", "ci_high", "p", "diễn giải"]]) + "\n")
    dl = res / "delta.csv"
    if dl.exists() and dl.stat().st_size > 10:
        d = pd.read_csv(dl)
        d = d[(d.metric == "recall")]
        s.append("### Δ recall theo nhóm (A − B)\n\n"
                 + md(d[["A", "B", "group", "n_gold", "A_score", "B_score", "delta", "ci_low", "ci_high", "p", "p_holm"]]) + "\n")
    pt = res / "per_type.csv"
    if pt.exists():
        t = pd.read_csv(pt).pivot(index="type", columns="model", values="f1_mean").reset_index()
        s.append("### F1 theo loại entity\n\n" + t.to_markdown(index=False, floatfmt=".3f") + "\n")
    return "\n".join(s)


def main():
    out = OUT_ROOT / "report_draft.md"
    parts = ["# Báo cáo nháp — Char-level representation trong NER trên WNUT-17 (Q1)\n",
             "_Tự động sinh bởi src/report.py. Các câu 'diễn giải' chỉ là gợi ý máy móc; cần đọc lại._\n"]
    eda = OUT_ROOT / "eda" / "summary.md"
    if eda.exists():
        parts.append("## 1. Dữ liệu\n\n" + eda.read_text(encoding="utf-8").split("\n", 1)[1])
    sizes = OUT_ROOT / "groups" / "sizes.csv"
    if sizes.exists():
        parts.append("## 2. Kích thước nhóm entity\n\n" + pd.read_csv(sizes).to_markdown(index=False) + "\n\n"
                     "Lưu ý: tập test WNUT-17 được xây để gần như không trùng entity với train, nên nhóm `seen` rất nhỏ. "
                     "Các so sánh chính dùng nhóm theo tần suất từ (`oov_train`, `rarew_1to2`, `freqw_3plus`), "
                     "OOV embedding (`oov_emb`) và độ mới của entity (`unseen_novel` vs `unseen_partial`). "
                     "So sánh seen/unseen đúng nghĩa nằm ở thí nghiệm phụ resplit (cuối báo cáo).\n")
    parts.append(section(OUT_ROOT, "3–5. Kết quả trên test chính thức"))
    err = sorted((OUT_ROOT / "errors").glob("*/contrast_by_feature.csv")) if (OUT_ROOT / "errors").exists() else []
    for p in err:
        parts.append(f"\n### Phân tích lỗi: {p.parent.name}\n\n"
                     + md(pd.read_csv(p), ".0f") + "\n\n"
                     + md(pd.read_csv(p.parent / "error_types.csv"), ".0f") + "\n")
    rs = ROOT / "outputs_resplit"
    if rs.exists():
        parts.append(section(rs, "Thí nghiệm phụ: resplit (test = 20% train giữ lại, có nhóm seen thật)"))
    parts.append("\n## 6. Kết luận Q1\n\n_(Viết sau khi đọc các bảng trên: char-level giúp ở nhóm nào, mô hình nào, "
                 "mức độ, có ý nghĩa thống kê không; hạn chế: một dataset, nhỏ, một ngôn ngữ.)_\n")
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
