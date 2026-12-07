# ==============================================================================
# BÀI 1: QUÉT VÀ LÀM PHẲNG TÀI LIỆU TỰ ĐỘNG (DOCUMENT SCANNER)
# Kỹ thuật: Canny Edge + Contours + approxPolyDP + Perspective Transform + Adaptive Threshold
# ==============================================================================

import os
import sys
import cv2
import numpy as np

# Cấu hình thư mục cache tạm cho Matplotlib tránh cảnh báo phân quyền trên Windows
temp_cache = os.path.join(os.environ.get("TEMP", "C:/Temp"), "matplotlib_cache")
os.makedirs(temp_cache, exist_ok=True)
os.environ["MPLCONFIGDIR"] = temp_cache

import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def tao_anh_tai_lieu_gia_lap():
    """Tạo ảnh giả lập một tờ tài liệu bị chụp nghiêng trên nền bàn."""
    doc = np.full((500, 380, 3), 245, dtype=np.uint8)
    cv2.rectangle(doc, (20, 20), (360, 480), (40, 40, 40), 2)
    cv2.putText(doc, "HOA DON BAN HANG", (45, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (10, 10, 10), 2)
    for i in range(6):
        y = 130 + i * 50
        cv2.putText(doc, f"San pham {i+1}:  150.000 VND", (45, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2)

    # Tạo phông nền bàn có nhiễu nhẹ
    bg = np.full((650, 650, 3), 65, dtype=np.uint8)
    noise = np.random.randint(-10, 10, bg.shape, dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Biến đổi phối cảnh để tờ giấy nằm nghiêng trong ảnh nền
    src_pts = np.float32([[0, 0], [380, 0], [380, 500], [0, 500]])
    dst_pts = np.float32([[140, 70], [510, 110], [470, 580], [80, 530]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_doc = cv2.warpPerspective(doc, M, (650, 650))

    mask = np.zeros((650, 650), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    bg[mask == 255] = warped_doc[mask == 255]
    return bg


def sap_xep_4_dinh(pts):
    """Sắp xếp 4 điểm theo thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def quet_tai_lieu(img):
    orig = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    # Tìm các đường viền và chọn đa giác 4 đỉnh lớn nhất
    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    doc_cnt = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_cnt = approx
            break

    if doc_cnt is None:
        raise ValueError("Không tìm thấy đường viền 4 góc của tài liệu.")

    detected_img = orig.copy()
    cv2.drawContours(detected_img, [doc_cnt], -1, (0, 255, 0), 3)

    # Tính kích thước đầu ra và áp dụng biến đổi phối cảnh
    pts = sap_xep_4_dinh(doc_cnt.reshape(4, 2))
    (tl, tr, br, bl) = pts
    maxWidth = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    maxHeight = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(orig, M, (maxWidth, maxHeight))

    # Số hóa văn bản đen-trắng bằng ngưỡng thích nghi
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    scanned = cv2.adaptiveThreshold(
        warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10
    )
    return detected_img, warped, scanned


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "ket_qua")
    os.makedirs(out_dir, exist_ok=True)

    img_input = tao_anh_tai_lieu_gia_lap()
    img_detected, img_warped, img_scanned = quet_tai_lieu(img_input)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(img_detected, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Phát hiện 4 góc tài liệu")
    axes[1].imshow(cv2.cvtColor(img_warped, cv2.COLOR_BGR2RGB))
    axes[1].set_title("2. Sau biến đổi phối cảnh")
    axes[2].imshow(img_scanned, cmap="gray")
    axes[2].set_title("3. Kết quả Scan (Adaptive Threshold)")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "bai_1_quet_tai_lieu.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"[Bài 1] Đã lưu kết quả tại: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
