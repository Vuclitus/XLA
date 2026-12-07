# ==============================================================================
# BÀI 3: PHÁT HIỆN LÀN ĐƯỜNG CHO XE TỰ HÀNH (LANE DETECTION)
# Kỹ thuật: Canny Edge + ROI Masking + Probabilistic Hough Transform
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


def tao_anh_duong_bo_gia_lap():
    """Tạo ảnh giả lập góc nhìn camera hành trình trên đường cao tốc."""
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[:270, :] = (230, 190, 140)
    pts_road = np.array([[0, 540], [380, 270], [580, 270], [960, 540]], np.int32)
    cv2.fillPoly(img, [pts_road], (70, 70, 70))
    cv2.fillPoly(img, [np.array([[0, 540], [0, 270], [380, 270]])], (50, 130, 50))
    cv2.fillPoly(img, [np.array([[960, 540], [960, 270], [580, 270]])], (50, 130, 50))

    # Vạch kẻ làn đường bên trái (vạch đứt màu trắng)
    for t in np.linspace(0.15, 0.95, 5):
        y1 = int(270 + t * 250)
        y2 = int(270 + (t + 0.08) * 250)
        x1 = int(430 - (y1 - 270) * 0.85)
        x2 = int(430 - (y2 - 270) * 0.85)
        cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 8)

    # Vạch kẻ làn đường bên phải (vạch liền màu vàng)
    cv2.line(img, (530, 285), (780, 530), (0, 220, 255), 8)
    return img


def tao_toa_do_duong_thang(img_shape, line_params):
    slope, intercept = line_params
    y1 = img_shape[0]
    y2 = int(y1 * 0.56)
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])


def phat_hien_lan_duong(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # Định nghĩa vùng quan tâm (ROI) hình thang ở nửa dưới ảnh
    h, _ = img.shape[:2]
    roi_vertices = np.array([[(100, h), (400, int(h * 0.53)), (560, int(h * 0.53)), (880, h)]], dtype=np.int32)
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, roi_vertices, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    # Phát hiện đoạn thẳng bằng HoughLinesP
    lines = cv2.HoughLinesP(
        masked_edges, rho=2, theta=np.pi / 180, threshold=40, minLineLength=30, maxLineGap=100
    )

    left_fit, right_fit = [], []
    if lines is not None:
        for line in np.reshape(lines, (-1, 4)):
            x1, y1, x2, y2 = line
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1
            if slope < -0.5:
                left_fit.append((slope, intercept))
            elif slope > 0.5:
                right_fit.append((slope, intercept))

    overlay = img.copy()
    if left_fit and right_fit:
        left_avg = np.average(left_fit, axis=0)
        right_avg = np.average(right_fit, axis=0)
        l_line = tao_toa_do_duong_thang(img.shape, left_avg)
        r_line = tao_toa_do_duong_thang(img.shape, right_avg)

        poly_pts = np.array([[
            (l_line[0], l_line[1]), (l_line[2], l_line[3]),
            (r_line[2], r_line[3]), (r_line[0], r_line[1])
        ]], dtype=np.int32)
        cv2.fillPoly(overlay, poly_pts, (0, 220, 0))
        cv2.line(overlay, (l_line[0], l_line[1]), (l_line[2], l_line[3]), (0, 0, 255), 6)
        cv2.line(overlay, (r_line[0], r_line[1]), (r_line[2], r_line[3]), (0, 0, 255), 6)

    output = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
    return masked_edges, output


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "ket_qua")
    os.makedirs(out_dir, exist_ok=True)

    img_road = tao_anh_duong_bo_gia_lap()
    roi_edges, img_lane = phat_hien_lan_duong(img_road)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(cv2.cvtColor(img_road, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Ảnh camera hành trình gốc")
    axes[1].imshow(roi_edges, cmap="gray")
    axes[1].set_title("2. Biên Canny trong vùng ROI")
    axes[2].imshow(cv2.cvtColor(img_lane, cv2.COLOR_BGR2RGB))
    axes[2].set_title("3. Kết quả phát hiện làn đường")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "bai_3_phat_hien_lan_duong.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"[Bài 3] Đã lưu kết quả tại: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
