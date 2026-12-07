# ==============================================================================
# BÀI 7: PHÁT HIỆN VÀ THEO DÕI CHUYỂN ĐỘNG QUA LUỒNG ẢNH
# Kỹ thuật: MOG2 Background Subtraction + Morphology + Contours Trajectory
# ==============================================================================

import os
import sys
import cv2
import numpy as np

temp_cache = os.path.join(os.environ.get("TEMP", "C:/Temp"), "matplotlib_cache")
os.makedirs(temp_cache, exist_ok=True)
os.environ["MPLCONFIGDIR"] = temp_cache

import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def tao_chuoi_khung_hinh_gia_lap(num_frames=30):
    """Tạo chuỗi 30 khung hình mô phỏng camera quan sát có 2 vật thể chuyển động."""
    frames = []
    bg = np.full((360, 600, 3), 75, dtype=np.uint8)
    cv2.rectangle(bg, (0, 0), (600, 90), (50, 120, 50), -1)
    cv2.line(bg, (0, 225), (600, 225), (200, 200, 200), 4)

    for t in range(num_frames):
        frame = bg.copy()
        noise = np.random.randint(-5, 6, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Vật thể 1: Xe hình chữ nhật chạy từ trái sang phải
        x1 = 40 + t * 16
        cv2.rectangle(frame, (x1, 140), (x1 + 70, 185), (220, 120, 40), -1)

        # Vật thể 2: Vật thể tròn di chuyển chéo từ phải sang trái
        x2 = 540 - t * 14
        y2 = 290 - int(t * 1.5)
        cv2.circle(frame, (x2, y2), 22, (40, 200, 230), -1)

        frames.append(frame)
    return frames


def theo_doi_chuyen_dong(frames):
    backSub = cv2.createBackgroundSubtractorMOG2(history=20, varThreshold=35, detectShadows=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    trajectory_pts = []
    last_mask = None
    last_vis = None

    for idx, frame in enumerate(frames):
        fg_mask = backSub.apply(frame)

        # Chỉ giữ lại tiền cảnh chắc chắn (255), loại bỏ bóng đổ (127)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        vis = frame.copy()
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if idx >= 5:
            for c in contours:
                if cv2.contourArea(c) < 400:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cx, cy = x + w // 2, y + h // 2
                trajectory_pts.append((cx, cy))

        for pt in trajectory_pts:
            cv2.circle(vis, pt, 3, (0, 0, 255), -1)

        last_mask = fg_mask
        last_vis = vis

    return frames[0], last_mask, last_vis


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "ket_qua")
    os.makedirs(out_dir, exist_ok=True)

    video_frames = tao_chuoi_khung_hinh_gia_lap(num_frames=30)
    first_f, final_mask, final_track = theo_doi_chuyen_dong(video_frames)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].imshow(cv2.cvtColor(first_f, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Khung hình đầu (Frame #1)")
    axes[1].imshow(final_mask, cmap="gray")
    axes[1].set_title("2. Mặt nạ tiền cảnh MOG2 (Frame #30)")
    axes[2].imshow(cv2.cvtColor(final_track, cv2.COLOR_BGR2RGB))
    axes[2].set_title("3. Định vị & Quỹ đạo chuyển động")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "bai_7_theo_doi_chuyen_dong.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"[Bài 7] Đã lưu kết quả tại: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
