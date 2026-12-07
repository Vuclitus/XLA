# ==============================================================================
# BÀI 5: XÓA VẬT THỂ THỪA TỰ ĐỘNG BẰNG INPAINTING VÀ PHÂN VÙNG MÀU
# Kỹ thuật: HSV Color Segmentation + Morphological Dilation + Telea Inpainting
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


def tao_anh_co_vat_the_thua():
    """Tạo ảnh phong cảnh có bầu trời gradient, bãi cỏ và dòng chữ/vết đỏ cần xóa."""
    img = np.zeros((420, 600, 3), dtype=np.uint8)
    for y in range(280):
        img[y, :] = (235 - y // 3, 180 - y // 4, 90)
    img[280:, :] = (50, 155, 60)
    cv2.circle(img, (480, 95), 42, (60, 230, 250), -1)

    img_dirty = img.copy()
    cv2.putText(img_dirty, "CONFIDENTIAL", (120, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 1.7, (20, 20, 240), 5)
    cv2.line(img_dirty, (80, 330), (500, 310), (15, 15, 235), 6)
    return img, img_dirty


def xoa_vat_the_inpainting(img_dirty):
    # 1. Chuyển sang không gian màu HSV để phát hiện vùng màu đỏ
    hsv = cv2.cvtColor(img_dirty, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)

    # 2. Giãn nở mặt nạ để bao phủ hết viền vật thể thừa
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_dilated = cv2.dilate(mask, kernel, iterations=2)

    # 3. Dùng thuật toán Telea Inpainting để lấp đầy vùng khuyết
    inpainted = cv2.inpaint(img_dirty, mask_dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return mask_dilated, inpainted


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "ket_qua")
    os.makedirs(out_dir, exist_ok=True)

    _, img_dirty = tao_anh_co_vat_the_thua()
    mask_clean, img_restored = xoa_vat_the_inpainting(img_dirty)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].imshow(cv2.cvtColor(img_dirty, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Ảnh gốc có vật thể thừa")
    axes[1].imshow(mask_clean, cmap="gray")
    axes[1].set_title("2. Mặt nạ phát hiện (HSV + Dilate)")
    axes[2].imshow(cv2.cvtColor(img_restored, cv2.COLOR_BGR2RGB))
    axes[2].set_title("3. Kết quả sau Inpainting")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "bai_5_xoa_vat_the_inpainting.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"[Bài 5] Đã lưu kết quả tại: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
