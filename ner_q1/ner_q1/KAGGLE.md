# Chạy nhánh Transformer trên Kaggle (GPU miễn phí)

Laptop không có GPU NVIDIA nên fine-tune Transformer bằng CPU sẽ mất nhiều ngày và giữ máy ở mức tải cao liên tục. Kaggle cho dùng GPU T4 miễn phí, khoảng 30 giờ mỗi tuần.

## Chuẩn bị (một lần)

1. Đăng nhập kaggle.com và xác minh số điện thoại (bắt buộc để notebook được bật Internet).
2. **Datasets → New Dataset**, upload file `ner_q1.zip` và đặt tên, ví dụ `ner-q1`. Kaggle sẽ tự giải nén.
3. **Code → New Notebook**. Ở khung bên phải:
   - Session options → Accelerator: **GPU T4 x1**
   - Session options → Internet: **On**
   - Add Input → chọn dataset `ner-q1`

## Các cell cần chạy

**Cell 1: chép code sang thư mục ghi được**
```python
import glob, os, shutil
src = glob.glob('/kaggle/input/**/run.py', recursive=True)
if src:
    shutil.copytree(os.path.dirname(src[0]), '/kaggle/working/ner_q1', dirs_exist_ok=True)
else:
    shutil.unpack_archive(glob.glob('/kaggle/input/**/ner_q1.zip', recursive=True)[0], '/kaggle/working')
os.chdir('/kaggle/working/ner_q1')
!pip install -q emoji tabulate
!python run.py check
```

**Cell 2: huấn luyện.** Nên chạy từng mô hình một để mỗi lần không quá lâu.
```python
!python run.py tf --models bertweet --seeds 1 2 3
!python run.py tf --models roberta  --seeds 1 2 3
!python run.py tf --models byt5     --seeds 1 2 3
!python run.py tf --models canine   --seeds 1 2 3
```

**Cell 3: nén kết quả để tải về.** Chạy cell này sau mỗi mô hình để không mất kết quả nếu phiên Kaggle bị ngắt.
```python
!cd /kaggle/working/ner_q1 && zip -qr /kaggle/working/tf_runs.zip outputs/runs
```
Tải `tf_runs.zip` ở panel **Output** bên phải.

## Đưa kết quả về laptop

Giải nén `tf_runs.zip` vào thư mục `ner_q1` trên máy, để các thư mục `outputs/runs/bertweet`, `outputs/runs/byt5`... nằm cạnh kết quả BiLSTM. Sau đó chạy:
```bat
python run.py analyze
python run.py pack
```

## Lưu ý

- Mỗi phiên Kaggle tối đa 12 giờ. Thư mục `/kaggle/working` sẽ mất khi tắt phiên, nên hãy tải `tf_runs.zip` về sau mỗi mô hình.
- Nếu báo lỗi không tìm thấy CANINE (một số bản `transformers` mới đã bỏ mô hình này), chạy `!pip install -q "transformers<5"` rồi chạy lại, hoặc bỏ qua CANINE.
- Nếu hết bộ nhớ GPU với ByT5, chạy trực tiếp: `!python src/train_tf.py --model byt5 --seed 1 --batch 4 --grad_accum 4`.
- Colab cũng làm tương tự: upload zip, `!unzip -q ner_q1.zip`, `%cd ner_q1`, rồi chạy các lệnh như trên.
