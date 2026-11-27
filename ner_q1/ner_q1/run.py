"""Điều phối toàn bộ thí nghiệm. Chạy từ thư mục gốc dự án.

  python run.py check       kiểm tra môi trường, cấu hình bảo vệ máy, tự kiểm tra code
  python run.py emb         tải GloVe Twitter và chỉ giữ phần cần dùng (~15 MB)
  python run.py smoke       chạy thử vài phút
  python run.py data        GĐ1–2: EDA + chia nhóm entity
  python run.py lstm        GĐ3–4: BiLSTM-CRF (chạy nhiều phiên, tự tiếp tục)
  python run.py status      xem đã chạy bao nhiêu / còn bao nhiêu
  python run.py tf          GĐ3–4: Transformer (chỉ chạy khi có GPU; xem KAGGLE.md)
  python run.py resplit     thí nghiệm phụ có nhóm seen thật
  python run.py analyze     GĐ5–6: so sánh, bootstrap, phân tích lỗi, báo cáo nháp
  python run.py pack        nén kết quả thành results_to_send.zip

BẢO VỆ MÁY (profile 'laptop', mặc định khi không có GPU NVIDIA):
  - giới hạn số luồng CPU, chạy ở mức ưu tiên thấp (máy vẫn dùng bình thường được)
  - nghỉ sau mỗi epoch và giữa các lần chạy để CPU hạ nhiệt
  - mỗi phiên tối đa --max_hours giờ rồi tự dừng; chạy lại lệnh để tiếp tục
  - không chạy khi máy đang dùng pin (trừ khi --allow_battery)
  - dừng nhẹ nhàng: tạo file tên STOP trong thư mục dự án -> dừng sau lần chạy hiện tại
  - dừng nếu ổ đĩa còn dưới 2 GB
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
STOP = ROOT / "STOP"
ALL_VARIANTS = ["word", "word_char_cnn", "word_char_lstm", "word_wide", "char_cnn_only", "word_case", "word_char_cnn_case"]
CORE_VARIANTS = ALL_VARIANTS[:4]
RESPLIT_VARIANTS = ["word", "word_char_cnn", "word_case", "word_char_cnn_case"]
TF_MODELS = ["bertweet", "roberta", "canine", "byt5"]
ERR_PAIRS = [("word_char_cnn", "word"), ("word_char_lstm", "word"), ("byt5", "roberta"), ("canine", "roberta")]

CPU = os.cpu_count() or 4
PROFILES = {
    # laptop: dùng khoảng 1/3 số luồng CPU, nghỉ thường xuyên, phiên tối đa 3 giờ
    "laptop": dict(threads=max(2, min(6, CPU // 3)), epoch_pause=3, cooldown=120, max_hours=3.0,
                   epochs=30, patience=5, seeds=[1, 2, 3], variants=CORE_VARIANTS),
    # full: cho máy có GPU / Kaggle / Colab
    "full": dict(threads=0, epoch_pause=0, cooldown=0, max_hours=0, epochs=50, patience=10,
                 seeds=[1, 2, 3, 4, 5], variants=ALL_VARIANTS),
}


# ------------------------------------------------------------------ tiện ích hệ thống
def has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def on_battery():
    """True nếu đang chạy pin, False nếu cắm sạc, None nếu không xác định được."""
    try:
        if os.name == "nt":
            import ctypes

            class SPS(ctypes.Structure):
                _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                            ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                            ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
            s = SPS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
                return {0: True, 1: False}.get(s.ACLineStatus & 0xFF)
        else:
            ac = list(Path("/sys/class/power_supply").glob("A*/online"))
            if ac:
                return not any(p.read_text().strip() == "1" for p in ac)
    except Exception:
        pass
    return None


def disk_free_gb():
    import shutil
    return shutil.disk_usage(ROOT).free / 1e9


class Session:
    def __init__(self, a):
        self.a, self.t0, self.ran = a, time.time(), 0

    def guard(self):
        """Gọi trước mỗi lần huấn luyện. Thoát nhẹ nhàng nếu cần cho máy nghỉ."""
        a = self.a
        if STOP.exists():
            STOP.unlink()
            sys.exit("Thấy file STOP -> dừng. (Đã xóa file STOP; chạy lại lệnh để tiếp tục.)")
        hrs = (time.time() - self.t0) / 3600
        if a.max_hours and hrs >= a.max_hours:
            sys.exit(f"Đã chạy {hrs:.1f} giờ (giới hạn --max_hours {a.max_hours}). Dừng để máy nghỉ; "
                     "chạy lại cùng lệnh để tiếp tục từ chỗ dở.")
        if not a.allow_battery and on_battery():
            sys.exit("Máy đang chạy bằng pin -> dừng để bảo vệ pin. Cắm sạc rồi chạy lại (hoặc thêm --allow_battery).")
        if disk_free_gb() < 2:
            sys.exit("Ổ đĩa còn dưới 2 GB trống -> dừng để tránh đầy ổ.")
        if self.ran and a.cooldown:
            print(f"... nghỉ {a.cooldown}s cho CPU hạ nhiệt (Ctrl+C để dừng an toàn)", flush=True)
            time.sleep(a.cooldown)
        self.ran += 1


def sh(script, *args, env=None, check=True):
    cmd = [sys.executable, str(SRC / script), *map(str, args)]
    print("\n$", " ".join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})})
    if r.returncode != 0:
        msg = f"[LỖI] {script} {' '.join(map(str, args))} (mã {r.returncode})"
        if check:
            sys.exit(msg)
        print(msg, "-> bỏ qua, chạy tiếp")
    return r.returncode == 0


def out_root(env):
    return Path(env.get("NERQ1_OUT", ROOT / "outputs"))


def done(env, name, seed):
    return (out_root(env) / "runs" / name / f"seed{seed}" / "metrics.json").exists()


# ------------------------------------------------------------------ các giai đoạn
def stage_data(env):
    sh("eda.py", env=env)
    sh("groups.py", env=env)


def stage_lstm(a, env, sess, extra=()):
    todo = [(v, s) for v in a.variants for s in a.seeds if a.force or not done(env, v, s)]
    print(f"BiLSTM: còn {len(todo)} lần chạy | luồng CPU={a.threads or 'tất cả'} | nghỉ {a.cooldown}s giữa các lần")
    for v, s in todo:
        sess.guard()
        sh("train_lstm.py", "--variant", v, "--seed", s, "--epochs", a.epochs, "--patience", a.patience,
           *extra, env=env, check=False)


def stage_tf(a, env, sess, extra=()):
    if not has_cuda() and not a.allow_cpu_tf:
        print("\n[Bỏ qua Transformer] Máy không có GPU NVIDIA. Fine-tune Transformer bằng CPU sẽ mất nhiều ngày và "
              "giữ CPU ở mức tải cao liên tục. Hãy chạy phần này trên Kaggle/Colab theo hướng dẫn trong KAGGLE.md.")
        return
    for m in a.models:
        for s in a.seeds:
            if done(env, m, s) and not a.force:
                print(f"- bỏ qua {m} seed{s} (đã có)"); continue
            sess.guard()
            bs = ["--batch", "8", "--grad_accum", "2"] if m == "byt5" else []
            sh("train_tf.py", "--model", m, "--seed", s, *bs, *extra, env=env, check=False)


def stage_analyze(env, errors=True):
    if not sh("compare.py", env=env, check=False):
        return
    if errors:
        runs = out_root(env) / "runs"
        for A, B in ERR_PAIRS:
            if (runs / A).exists() and (runs / B).exists():
                sh("error_analysis.py", "--a", A, "--b", B, env=env, check=False)
    sh("report.py", env={**env, "NERQ1_OUT": str(ROOT / "outputs")}, check=False)


def stage_status(a):
    import json
    for label, env, variants in [("Chính", "outputs", a.variants + [m for m in TF_MODELS]),
                                 ("Resplit", "outputs_resplit", RESPLIT_VARIANTS)]:
        runs = ROOT / env / "runs"
        rows, times = [], []
        for v in variants:
            got = [s for s in a.seeds if (runs / v / f"seed{s}" / "metrics.json").exists()]
            for s in got:
                times.append(json.loads((runs / v / f"seed{s}" / "metrics.json").read_text(encoding="utf-8")).get("train_time_s", 0))
            if v in TF_MODELS and not got:
                continue
            rows.append(f"  {v:20s} {len(got)}/{len(a.seeds)}  seed đã xong: {got}")
        print(f"[{label}] ({runs})"); print("\n".join(rows) or "  (chưa có)")
        left = sum(len(a.seeds) - len([s for s in a.seeds if (runs / v / f'seed{s}' / 'metrics.json').exists()])
                   for v in variants if v not in TF_MODELS)
        if times and left:
            avg = sum(times) / len(times) + a.cooldown
            print(f"  ước tính BiLSTM còn lại: ~{left * avg / 3600:.1f} giờ (≈{max(1, round(left * avg / 3600 / a.max_hours)) if a.max_hours else 1} phiên)")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "emb", "smoke", "data", "lstm", "status", "tf", "analyze",
                                      "resplit", "all", "pack"])
    ap.add_argument("--profile", choices=["auto", "laptop", "full"], default="auto",
                    help="auto: 'full' nếu có GPU NVIDIA, ngược lại 'laptop'")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None, help="tên biến thể, hoặc 'all'")
    ap.add_argument("--models", nargs="+", default=TF_MODELS)
    ap.add_argument("--threads", type=int, default=None, help="số luồng CPU tối đa cho huấn luyện")
    ap.add_argument("--max_hours", type=float, default=None, help="thời lượng tối đa mỗi phiên (0 = không giới hạn)")
    ap.add_argument("--cooldown", type=int, default=None, help="giây nghỉ giữa hai lần chạy")
    ap.add_argument("--epoch_pause", type=float, default=None, help="giây nghỉ sau mỗi epoch")
    ap.add_argument("--allow_battery", action="store_true")
    ap.add_argument("--allow_cpu_tf", action="store_true", help="vẫn chạy Transformer trên CPU (không khuyến nghị)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--with_tf", action="store_true", help="resplit: chạy cả Transformer (cần GPU)")
    ap.add_argument("--with_resplit", action="store_true", help="all: chạy thêm resplit")
    a = ap.parse_args()

    user_variants = a.variants
    prof_name = a.profile if a.profile != "auto" else ("full" if has_cuda() else "laptop")
    prof = PROFILES[prof_name]
    for k in ["threads", "max_hours", "cooldown", "epoch_pause", "seeds", "variants"]:
        if getattr(a, k) is None:
            setattr(a, k, prof[k])
    if a.variants == ["all"]:
        a.variants = ALL_VARIANTS
    a.epochs, a.patience = prof["epochs"], prof["patience"]
    base_env = {"NERQ1_THREADS": str(a.threads), "NERQ1_EPOCH_PAUSE": str(a.epoch_pause), "NERQ1_LOW_PRIORITY": "1"}
    if a.threads:
        base_env.update({k: str(a.threads) for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]})
    env_main = {**base_env, "NERQ1_DATA": str(ROOT / "data"), "NERQ1_OUT": str(ROOT / "outputs")}
    env_rs = {**base_env, "NERQ1_DATA": str(ROOT / "data_resplit"), "NERQ1_OUT": str(ROOT / "outputs_resplit")}
    sess = Session(a)
    print(f"[profile={prof_name}] luồng={a.threads or 'tất cả'}/{CPU}, nghỉ epoch={a.epoch_pause}s, "
          f"nghỉ giữa lần chạy={a.cooldown}s, tối đa {a.max_hours or '∞'} giờ/phiên, seeds={a.seeds}")

    try:
        if a.stage == "check":
            print("Python", sys.version.split()[0], "| CPU luồng:", CPU)
            for m in ["torch", "transformers", "numpy", "pandas", "scipy", "matplotlib", "tabulate"]:
                try:
                    mod = __import__(m); print(f"  {m:13s} {getattr(mod, '__version__', 'ok')}")
                except ImportError:
                    print(f"  {m:13s} THIẾU" + (" (chỉ cần cho Transformer/Kaggle)" if m == "transformers" else " -> pip install -r requirements.txt"))
            print("  GPU NVIDIA:", "có" if has_cuda() else "không (Transformer sẽ chạy trên Kaggle)")
            b = on_battery()
            print("  Nguồn điện:", {True: "ĐANG DÙNG PIN (cắm sạc trước khi chạy)", False: "đang cắm sạc", None: "không xác định"}[b])
            print(f"  Ổ đĩa trống: {disk_free_gb():.0f} GB")
            print("  GloVe đã lọc:", "có" if (ROOT / "embeddings" / "glove.twitter.27B.100d.wnut.txt").exists() else "CHƯA CÓ -> python run.py emb")
            sh("selftest.py", env=env_main)
        elif a.stage == "emb":
            sh("download_embeddings.py")
        elif a.stage == "smoke":
            env = {**base_env, "NERQ1_DATA": str(ROOT / "data"), "NERQ1_OUT": str(ROOT / "outputs_smoke")}
            a.seeds, a.force, a.cooldown = [1], True, 5
            a.variants, a.epochs = ["word", "word_char_cnn", "word_wide"], 2
            stage_data(env)
            t = time.time()
            stage_lstm(a, env, sess, ["--max_train", 300, "--max_eval", 200])
            sh("compare.py", "--n_boot", 200, env=env)
            sh("error_analysis.py", "--a", "word_char_cnn", "--b", "word", env=env)
            print(f"\nSMOKE TEST XONG sau {time.time() - t:.0f}s. Kết quả (vô nghĩa về số liệu) ở outputs_smoke/, có thể xóa.")
            print("Gửi đoạn output này cho Claude để ước lượng thời gian chạy thật trên máy bạn.")
        elif a.stage == "data":
            stage_data(env_main)
        elif a.stage == "lstm":
            stage_lstm(a, env_main, sess)
            print("\nBiLSTM: đã chạy xong mọi lần trong kế hoạch." if all(done(env_main, v, s) for v in a.variants for s in a.seeds)
                  else "\nCòn lần chạy chưa xong/lỗi; chạy lại lệnh để tiếp tục.")
        elif a.stage == "status":
            stage_status(a)
        elif a.stage == "tf":
            stage_tf(a, env_main, sess)
        elif a.stage == "analyze":
            stage_analyze(env_main)
        elif a.stage in ("resplit", "all"):
            if a.stage == "all":
                stage_data(env_main); stage_lstm(a, env_main, sess); stage_tf(a, env_main, sess); stage_analyze(env_main)
            if a.stage == "resplit" or a.with_resplit:
                if not (ROOT / "data_resplit").exists():
                    sh("resplit.py")
                stage_data(env_rs)
                # Mặc định resplit: baseline, char, đặc trưng chữ hoa, và char + chữ hoa (tách hai yếu tố)
                a.variants = user_variants or RESPLIT_VARIANTS
                if a.variants == ["all"]:
                    a.variants = ALL_VARIANTS
                stage_lstm(a, env_rs, sess)
                if a.with_tf:
                    stage_tf(a, env_rs, sess)
                sh("compare.py", env=env_rs, check=False)
                sh("report.py", env=env_main, check=False)
        elif a.stage == "pack":
            z = ROOT / "results_to_send.zip"
            n = 0
            with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
                for d in ["outputs", "outputs_resplit"]:
                    for p in (ROOT / d).rglob("*") if (ROOT / d).exists() else []:
                        if p.is_file() and "cache" not in p.parts and p.suffix not in (".pt", ".bin", ".safetensors"):
                            f.write(p, p.relative_to(ROOT)); n += 1
            print(f"Đã nén {n} file vào {z} ({z.stat().st_size / 1e6:.1f} MB). Gửi file này lại cho Claude.")
    except KeyboardInterrupt:
        print("\nĐã dừng theo Ctrl+C. Lần chạy dở dang sẽ được chạy lại từ đầu ở phiên sau; các lần đã xong được giữ nguyên.")
        sys.exit(130)


if __name__ == "__main__":
    main()
