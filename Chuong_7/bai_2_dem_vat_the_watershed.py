# ==============================================================================
# BÀI 2: ĐẾM VẬT THỂ DÍNH NHAU BẰNG THUẬT TOÁN WATERSHED
# Kỹ thuật: Otsu Threshold + Morphology + Distance Transform + Watershed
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


def tao_anh_vat_the_dinh_nhau():
    """Tạo ảnh giả lập gồm 8 hình tròn (có các cụm dính sát nhau)."""
    img = np.full((450, 550, 3), 30, dtype=np.uint8)
    circles = [
        (100, 100, 45), (175, 110, 45),                 # Cụm 2 hình dính nhau
        (360, 110, 42), (430, 120, 42), (395, 180, 42), # Cụm 3 hình dính nhau
        (120, 310, 50),                                 # Hình đứng riêng
        (310, 330, 48), (390, 340, 48)                  # Cụm 2 hình dính nhau
    ]
    for (x, y, r) in circles:
        cv2.circle(img, (x, y), r, (210, 220, 230), -1)
        cv2.circle(img, (x, y), r - 6, (235, 240, 245), -1)

    noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


def dem_vat_the_watershed(img):
    result = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Phân ngưỡng Otsu
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. Loại bỏ nhiễu nhỏ bằng Morphological Opening
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # 3. Vùng nền chắc chắn (giãn nở)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # 4. Tìm tâm vật thể bằng Distance Transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.65 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # 5. Vùng ranh giới chưa xác định
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 6. Đánh nhãn thành phần liên thông (nền bắt đầu từ 1, unknown = 0)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # 7. Áp dụng Watershed (ranh giới được đánh dấu là -1)
    markers = cv2.watershed(result, markers)
    result[markers == -1] = [0, 0, 255]

    # Đếm và đánh số từng vật thể
    so_luong = 0
    for label in np.unique(markers):
        if label <= 1:
            continue
        so_luong += 1
        mask = np.zeros(gray.shape, dtype="uint8")
        mask[markers == label] = 255
        M = cv2.moments(mask)
        if M["m00"] > 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            cv2.putText(result, str(so_luong), (cX - 10, cY + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 180, 0), 2)

    return dist_transform, sure_fg, result, so_luong


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "ket_qua")
    os.makedirs(out_dir, exist_ok=True)

    img_coins = tao_anh_vat_the_dinh_nhau()
    dist_map, _, img_res, total = dem_vat_the_watershed(img_coins)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(img_coins, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Ảnh gốc (8 vật thể dính nhau)")
    axes[1].imshow(dist_map, cmap="jet")
    axes[1].set_title("2. Bản đồ Distance Transform")
    axes[2].imshow(cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"3. Kết quả Watershed (Đếm được: {total})")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "bai_2_dem_vat_the_watershed.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"[Bài 2] Đếm được {total} vật thể. Đã lưu kết quả tại: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
