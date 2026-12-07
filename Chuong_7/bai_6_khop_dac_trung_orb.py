# ==============================================================================
# BÀI 6: NHẬN DIỆN VÀ ĐỊNH VỊ MẪU SẢN PHẨM BỊ XOAY BẰNG ORB & HOMOGRAPHY
# Kỹ thuật: ORB Keypoints + BFMatcher + Lowe's Ratio Test + RANSAC Homography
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


def tao_anh_mau_va_canh():
    """Tạo ảnh mẫu giàu đặc trưng góc cạnh và ảnh cảnh chứa mẫu bị xoay."""
    tpl = np.full((200, 260), 230, dtype=np.uint8)
    cv2.rectangle(tpl, (10, 10), (250, 190), 30, 4)
    cv2.circle(tpl, (70, 75), 30, 50, 3)
    cv2.putText(tpl, "TECH", (115, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 20, 3)
    cv2.putText(tpl, "PRO-2026", (45, 155), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 3)

    scene = np.full((500, 650), 90, dtype=np.uint8)
    cv2.rectangle(scene, (40, 40), (180, 180), 180, 3)
    cv2.circle(scene, (540, 120), 60, 160, -1)
    cv2.putText(scene, "NOISE", (460, 440), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 200, 3)

    M = cv2.getRotationMatrix2D((130, 100), -28, 0.85)
    M[0, 2] += 180
    M[1, 2] += 140
    warped_tpl = cv2.warpAffine(tpl, M, (650, 500))

    mask_tpl = np.full(tpl.shape, 255, dtype=np.uint8)
    warped_mask = cv2.warpAffine(mask_tpl, M, (650, 500))
    scene[warped_mask > 128] = warped_tpl[warped_mask > 128]
    return tpl, scene


def dinh_vi_vat_the_orb(tpl, scene):
    # 1. Trích xuất đặc trưng ORB
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(tpl, None)
    kp2, des2 = orb.detectAndCompute(scene, None)

    # 2. So khớp bằng BFMatcher + Lowe's Ratio Test
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des1, des2, k=2)
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]

    scene_color = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    tpl_color = cv2.cvtColor(tpl, cv2.COLOR_GRAY2BGR)

    matches_mask = None
    if len(good_matches) >= 8:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # 3. Ước lượng Homography bằng RANSAC
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if H is not None:
            matches_mask = mask.ravel().tolist()
            h, w = tpl.shape
            pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
            dst = cv2.perspectiveTransform(pts, H)
            cv2.polylines(scene_color, [np.int32(dst)], True, (0, 255, 0), 4, cv2.LINE_AA)

    img_matches = cv2.drawMatches(
        tpl_color, kp1, scene_color, kp2, good_matches, None,
        matchColor=(0, 255, 255), matchesMask=matches_mask, flags=2
    )
    return img_matches, len(good_matches)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "ket_qua")
    os.makedirs(out_dir, exist_ok=True)

    tpl_img, scene_img = tao_anh_mau_va_canh()
    res_matches, n_good = dinh_vi_vat_the_orb(tpl_img, scene_img)

    plt.figure(figsize=(14, 6))
    plt.imshow(cv2.cvtColor(res_matches, cv2.COLOR_BGR2RGB))
    plt.title(f"Khớp đặc trưng ORB + RANSAC Homography (Số điểm tốt: {n_good})")
    plt.axis("off")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "bai_6_khop_dac_trung_orb.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"[Bài 6] Tìm thấy {n_good} điểm khớp tốt. Đã lưu kết quả tại: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
