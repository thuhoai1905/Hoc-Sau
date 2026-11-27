# Q1: Char-level representation có giúp NER với entity mới/hiếm trên WNUT-17 không?

Gói này cài đặt đủ 6 giai đoạn của luồng thí nghiệm và được thiết kế cho **laptop không có GPU** (ví dụ Inspiron 16 5620, i5-1240P, 16 GB RAM, Intel Iris Xe). Dữ liệu WNUT-17 đã nằm sẵn trong `data/`.

## Phân chia công việc

| Phần | Chạy ở đâu | Thời gian |
|---|---|---|
| GĐ1–2: EDA, chia nhóm | laptop | vài giây |
| GĐ3–4: BiLSTM-CRF (4 biến thể × 3 seed) | laptop, chia thành nhiều phiên ≤ 3 giờ | khoảng vài phiên, xem `python run.py status` |
| GĐ3–4: Transformer | **Kaggle/Colab GPU miễn phí** (xem `KAGGLE.md`) | vài giờ GPU |
| GĐ5–6: phân tích, báo cáo | laptop | vài phút |

## Cách code bảo vệ máy

Khi không có GPU NVIDIA, chương trình tự dùng profile `laptop`:

- **Giới hạn CPU:** chỉ dùng khoảng 1/3 số luồng (5/16 luồng trên i5-1240P), nên quạt và nhiệt độ ở mức vừa phải và máy vẫn dùng bình thường được.
- **Ưu tiên thấp:** tiến trình huấn luyện chạy ở mức *Below normal*, nên Windows luôn ưu tiên các ứng dụng bạn đang dùng.
- **Nghỉ định kỳ:** nghỉ 3 giây sau mỗi epoch và 2 phút giữa hai lần chạy để CPU hạ nhiệt.
- **Phiên tối đa 3 giờ:** hết giờ thì tự dừng. Chạy lại cùng lệnh để tiếp tục, phần đã xong được giữ nguyên.
- **Không chạy khi dùng pin:** chương trình tự dừng nếu rút sạc, để bảo vệ pin.
- **Dừng an toàn bất cứ lúc nào:** nhấn `Ctrl+C`, hoặc tạo một file tên `STOP` trong thư mục `ner_q1` để chương trình dừng sau lần chạy hiện tại.
- **Tiết kiệm ổ đĩa:** GloVe (~1.5 GB) được tải một lần, chỉ giữ các vector cần dùng (~15 MB), rồi xóa file zip. Chương trình dừng nếu ổ còn dưới 2 GB trống.
- **Không đụng tới hệ thống:** mọi file chỉ được ghi trong thư mục `ner_q1`. Không cài dịch vụ, không đổi cài đặt Windows.

Mọi mức này đổi được, ví dụ `--threads 4 --max_hours 2 --cooldown 300`.

Lời khuyên: cắm sạc, kê máy trên mặt phẳng cứng để thoáng khí (không đặt trên chăn, gối), và để chế độ điện năng **Balanced**.

## 1. Cài đặt (một lần, trong Command Prompt)

```bat
cd đường\dẫn\tới\ner_q1
python -m venv .venv
.venv\Scripts\activate
pip install torch
pip install -r requirements.txt
python run.py check
python run.py emb
python run.py smoke
```

- `check`: kiểm tra thư viện, nguồn điện, dung lượng ổ, và tự kiểm tra CRF/metrics.
- `emb`: tải GloVe và lọc như mô tả ở trên.
- `smoke`: chạy thử vài phút. Gửi output của lệnh này cho Claude để ước lượng thời gian thật trên máy bạn.

Nếu dùng PowerShell mà bị chặn khi activate, chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần.

## 2. Chạy thật trên laptop

```bat
.venv\Scripts\activate
python run.py data          REM GĐ1–2
python run.py lstm          REM GĐ3–4: chạy tối đa 3 giờ rồi tự dừng
python run.py status        REM xem tiến độ, ước tính số phiên còn lại
python run.py lstm          REM phiên sau: tự chạy tiếp phần còn lại
python run.py resplit       REM thí nghiệm phụ (2 biến thể × 3 seed)
python run.py analyze       REM GĐ5–6
python run.py pack          REM -> results_to_send.zip
```

Kế hoạch mặc định trên laptop là 4 biến thể cốt lõi × 3 seed = 12 lần chạy. Nếu còn thời gian, bạn có thể mở rộng:
```bat
python run.py lstm --seeds 1 2 3 4 5 --variants all
```

## 3. Transformer trên Kaggle

Xem hướng dẫn trong `KAGGLE.md`. Chạy xong, tải `tf_runs.zip` về và giải nén vào thư mục `ner_q1`, rồi chạy `python run.py analyze`.

## 4. Mỗi giai đoạn nằm ở đâu

| Giai đoạn | File | Đầu ra |
|---|---|---|
| 1. Dữ liệu, tiền xử lý | `src/eda.py`, `src/common.py` | `outputs/eda/` |
| 2. Chia nhóm entity | `src/groups.py` | `outputs/groups/` |
| 3. BiLSTM-CRF ± char | `src/models_lstm.py`, `src/train_lstm.py` | `outputs/runs/<biến thể>/seed<k>/` |
| 3. Transformer | `src/train_tf.py` | `outputs/runs/<mô hình>/seed<k>/` |
| 4. Đo F1 | `src/metrics.py` (entity-level + surface F1) | `metrics.json`, `*_pred.tsv` |
| 5. So sánh theo nhóm | `src/compare.py` | `outputs/results/` |
| 5. Phân tích lỗi | `src/error_analysis.py` | `outputs/errors/` |
| 6. Báo cáo | `src/report.py` | `outputs/report_draft.md` |

**Biến thể BiLSTM-CRF** (mọi siêu tham số khác giữ nguyên):
- Cốt lõi:
  - `word`: baseline.
  - `word_char_cnn`: thêm Char-CNN (Ma & Hovy, 2016).
  - `word_char_lstm`: thêm Char-BiLSTM (Lample et al., 2016).
  - `word_wide`: baseline có **cùng số tham số** với `word_char_cnn`, để loại trừ giải thích "chỉ vì mô hình lớn hơn".
- Mở rộng (`--variants all`): `char_cnn_only`, `word_case`, `word_char_cnn_case`.

**Transformer:** `bertweet`, `roberta` (subword), `canine` (ký tự), `byt5` (byte). CharacterBERT không có bản chuẩn trên HuggingFace nên được thay bằng CANINE và ByT5.

## 5. Điều chỉnh thiết kế (quan trọng)

Tập test WNUT-17 **gần như không có entity seen**: chỉ 20/1079 entity trùng với train khi không phân biệt hoa thường, và 0 khi có phân biệt, vì shared task cố ý loại các entity đã có trong train. Do đó:

1. **Trên test chính thức,** các nhóm dùng để so sánh là:
   - `oov_train` (861 entity): có từ chưa gặp trong train; đối lập với `iv_train` (218).
   - `rarew_1to2` và `freqw_3plus`: theo tần suất từ hiếm nhất của entity.
   - `oov_emb`: có từ không nằm trong GloVe.
   - `unseen_novel` và `unseen_partial`: entity mới hoàn toàn so với entity có chung từ với entity trong train.
2. **Thí nghiệm phụ `resplit`** giữ lại 20% câu train làm test phụ, có khoảng 100 entity seen, để so sánh seen/unseen đúng nghĩa.

**Kiểm định chính cho Q1** nằm trong `outputs/results/interaction.csv`: so sánh Δ(nhóm khó) − Δ(nhóm dễ), với Δ = recall của mô hình có char trừ recall của đối chứng. Khoảng tin cậy 95% tính bằng paired bootstrap trên câu. File `delta.csv` có thêm p-value hiệu chỉnh Holm.

## 6. Quy ước

- Chọn epoch **chỉ theo F1 trên dev**; tập test chỉ dùng để báo cáo.
- Giữ nguyên chữ hoa/thường. Riêng việc tra GloVe thì hạ chữ thường và ánh xạ `@user`→`<user>`, URL→`<url>`, số→`<number>`.
- Recall là chỉ số chính khi so theo nhóm, vì nhóm được định nghĩa theo entity gold.
- Mẫu lỗi để gán nhãn tay được lấy **ngẫu nhiên** (`sample_errors_*.csv`, cột `nguyen_nhan_thu_cong`).

## 7. Gửi lại kết quả

Chạy `python run.py pack` rồi gửi `results_to_send.zip` (gồm dự đoán, metrics, bảng, biểu đồ; không có trọng số mô hình).
