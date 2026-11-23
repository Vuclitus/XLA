# ==============================================================================
# HỌC PHẦN: XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH
# CHƯƠNG 6: PHÂN VÙNG (PHÂN LỚP) ẢNH (IMAGE SEGMENTATION)
# ==============================================================================
# BÀI TẬP ÁP DỤNG 1 (Slide 17):
# Cho 1 ảnh màu (ảnh X-Quang, MRI, ảnh tự nhiên - ở đây sử dụng "anh_bien.jpg"),
# hãy sử dụng các thuật toán phân lớp để thực hiện các yêu cầu sau:
#
# 1. Sử dụng K-means:
#    - Phân cụm ảnh thành k cụm màu (ví dụ: k = 3, 4 hoặc 6).
#    - Hiển thị kết quả phân lớp ảnh mỗi vùng thể hiện một lớp màu 
#      (lưu mỗi ảnh ra 1 file riêng).
#
# 2. Sử dụng Region Growing (Lan tỏa vùng):
#    - Chọn 1–2 điểm hạt giống (seed) trong ảnh (người dùng chọn bằng chuột hoặc xác định sẵn).
#    - Phát triển vùng dựa trên điều kiện ngưỡng (chênh lệch cường độ < T).
#    - Tạo các ảnh phân vùng từ các vùng được mọc lên (lưu mỗi ảnh ra 1 file riêng).
#
# 3. So sánh và đánh giá:
#    - Với cùng một ảnh, phương pháp nào cho kết quả phân vùng "mịn" hơn?
#    - Phương pháp nào phụ thuộc nhiều vào tham số (k, seed, ngưỡng)?
# ==============================================================================

import os
import sys
import argparse
import numpy as np
import cv2

# Cấu hình thư mục cache tạm cho Matplotlib tránh cảnh báo phân quyền trên Windows
temp_cache = os.path.join(os.environ.get("TEMP", "C:/Temp"), "matplotlib_cache")
os.makedirs(temp_cache, exist_ok=True)
os.environ["MPLCONFIGDIR"] = temp_cache

import matplotlib.pyplot as plt

# Cấu hình hiển thị tiếng Việt UTF-8 cho console Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ==============================================================================
# PHẦN 1: THUẬT TOÁN K-MEANS CLUSTERING (SLIDE 7 - 10)
# ==============================================================================
# Mục đích: Nhóm các pixel có màu tương đồng vào một cụm, tạo thành các vùng ảnh
# có màu sắc hoặc cường độ ánh sáng tương tự.
#
# CÁC BƯỚC THỰC HIỆN (Slide 7):
#   1. Xác định số lượng cụm K (k = 3, 4, 6).
#   2. Chuyển đổi ảnh sang không gian màu phù hợp (RGB / BGR).
#   3. Khởi tạo K tâm cụm (centroids) ban đầu.
#   4. Tính khoảng cách Euclid và gán mỗi điểm ảnh vào cụm gần nhất:
#          d(P, C) = sqrt((R - Rc)^2 + (G - Gc)^2 + (B - Bc)^2)  (Slide 8)
#   5. Cập nhật tâm cụm bằng trung bình cộng các điểm ảnh trong cụm.
#   6. Lặp lại bước 4 và 5 cho đến khi hội tụ (tâm cụm không đổi hoặc đạt max_iter).
#   7. Xây dựng ảnh phân lớp.
# ==============================================================================

def kmeans_phan_cum_opencv(anh_bgr, k=3, max_iter=100, eps=0.2):
    """
    Phân cụm màu ảnh bằng thuật toán K-means (sử dụng thư viện OpenCV cv2.kmeans - Slide 10).
    Tham số:
        - anh_bgr: Ảnh màu BGR (H, W, 3)
        - k: Số lượng cụm cần chia (ví dụ: k = 3, 4, 6)
        - max_iter: Số vòng lặp tối đa (mặc định 100)
        - eps: Ngưỡng sai số dừng thay đổi tâm cụm (mặc định 0.2)
    Trả về:
        - segmented_img: Ảnh phân lớp đã gán tâm cụm cho từng pixel (H, W, 3)
        - labels_2d: Ma trận nhãn cụm của từng điểm ảnh (H, W)
        - centers: Danh sách tâm cụm dạng mảng số nguyên uint8 (k, 3)
    """
    h, w, c = anh_bgr.shape
    # Biến đổi mảng ảnh 3D thành mảng 2D (N, 3) kiểu float32
    pixel_values = anh_bgr.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    # Định nghĩa tiêu chí dừng cho K-means theo slide 10
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, eps)

    # Chạy K-means: 10 lần khởi tạo tâm ngẫu nhiên để chọn kết quả tối ưu
    _, labels, centers = cv2.kmeans(
        pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )

    centers = np.uint8(centers)
    labels = labels.flatten()

    # Thay mỗi điểm ảnh bằng màu của tâm cụm tương ứng
    segmented_img = centers[labels].reshape((h, w, c))
    labels_2d = labels.reshape((h, w))

    return segmented_img, labels_2d, centers


def kmeans_thu_cong(anh_bgr, k=3, max_iter=30, atol=1e-4, random_seed=42):
    """
    Thuật toán K-means thủ công bằng numpy mô phỏng slide 9.
    Giúp đối chiếu và kiểm chứng bản chất toán học của thuật toán.
    """
    h, w, c = anh_bgr.shape
    pixel_values = np.float32(anh_bgr.reshape((-1, 3)))

    # 1. Khởi tạo ngẫu nhiên k tâm cụm từ dữ liệu
    np.random.seed(random_seed)
    random_indices = np.random.choice(len(pixel_values), k, replace=False)
    centers = pixel_values[random_indices].copy()

    for _ in range(max_iter):
        # 2. Gán nhãn: tìm tâm cụm gần nhất cho từng pixel theo khoảng cách Euclid
        distances = np.linalg.norm(pixel_values[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(distances, axis=1)

        # 3. Tính lại tâm cụm bằng trung bình các điểm ảnh trong cụm
        new_centers = np.zeros_like(centers)
        for j in range(k):
            mask_j = (labels == j)
            if np.any(mask_j):
                new_centers[j] = pixel_values[mask_j].mean(axis=0)
            else:
                new_centers[j] = centers[j]

        # 4. Kiểm tra điều kiện hội tụ
        if np.allclose(centers, new_centers, atol=atol):
            centers = new_centers
            break
        centers = new_centers

    centers = np.uint8(centers)
    segmented_img = centers[labels].reshape((h, w, c))
    labels_2d = labels.reshape((h, w))
    return segmented_img, labels_2d, centers


# ==============================================================================
# PHẦN 2: THUẬT TOÁN LAN TỎA VÙNG - REGION GROWING (SLIDE 12 - 16)
# ==============================================================================
# NGUYÊN LÝ HOẠT ĐỘNG (Slide 12 - 16):
#   - Bắt đầu tại những điểm "hạt giống" (seed point).
#   - Phát triển vùng bằng cách thêm vào tập hạt giống các điểm lân cận
#     (sử dụng 4-lân cận hoặc 8-lân cận) thỏa mãn điều kiện sai khác cường độ:
#         |I(x, y) - I(seed)| <= Threshold (T)
#   - Lặp lại quá trình cho đến khi không còn điểm lân cận nào thỏa mãn.
# ==============================================================================

def region_growing_python(image_gray, seed, threshold=20):
    """
    Thuật toán lan tỏa vùng cài đặt thủ công bằng ngăn xếp (Stack DFS) theo Slide 16.
    Có tối ưu đánh dấu vùng trực tiếp để tránh lặp phần tử trong hàng đợi.
    """
    h, w = image_gray.shape
    region = np.zeros((h, w), dtype=np.uint8)

    seed_x, seed_y = int(seed[0]), int(seed[1])
    seed_x = max(0, min(w - 1, seed_x))
    seed_y = max(0, min(h - 1, seed_y))

    seed_val = int(image_gray[seed_y, seed_x])
    region[seed_y, seed_x] = 255
    stack = [(seed_x, seed_y)]

    while stack:
        x, y = stack.pop()
        # Xét 4 điểm lân cận
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and region[ny, nx] == 0:
                if abs(int(image_gray[ny, nx]) - seed_val) <= threshold:
                    region[ny, nx] = 255
                    stack.append((nx, ny))

    return region


def region_growing_opencv(image_gray, seed, threshold=25):
    """
    Thực hiện lan tỏa vùng (Region Growing) bằng cv2.floodFill chuẩn C++ của OpenCV.
    Cho kết quả tương đương tuyệt đối với thuật toán lan tỏa 4 lân cận nhưng tối ưu tốc độ.
    """
    h, w = image_gray.shape
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    img_copy = image_gray.copy()

    seed_x, seed_y = int(seed[0]), int(seed[1])
    seed_x = max(0, min(w - 1, seed_x))
    seed_y = max(0, min(h - 1, seed_y))

    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    cv2.floodFill(img_copy, mask, (seed_x, seed_y), 255,
                  loDiff=threshold, upDiff=threshold, flags=flags)

    region = mask[1:-1, 1:-1]
    return region


# Biến toàn cục nhận điểm click chuột
clicked_seeds = []

def mouse_callback(event, x, y, flags, param):
    """Bắt sự kiện click chuột trái để chọn điểm hạt giống từ người dùng."""
    global clicked_seeds
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_seeds.append((x, y))
        print(f" [+] Đã chọn điểm hạt giống {len(clicked_seeds)}: Tọa độ (x={x}, y={y})")


# ==============================================================================
# CHƯƠNG TRÌNH CHÍNH (MAIN)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Chương 6 - Bài 1: Phân lớp ảnh bằng K-Means và Region Growing")
    parser.add_argument("--interactive", action="store_true", help="Bật chế độ chọn điểm hạt giống bằng click chuột")
    parser.add_argument("--img", type=str, default="anh_bien.jpg", help="Tên file ảnh đầu vào")
    args = parser.parse_args()

    print("=" * 80)
    print("      CHƯƠNG TRÌNH XỬ LÝ ẢNH - CHƯƠNG 6: PHÂN VÙNG (PHÂN LỚP) ẢNH")
    print("                  BÀI TẬP ÁP DỤNG 1 (SLIDE 17)")
    print("=" * 80)

    # 1. Đường dẫn ảnh và tạo thư mục xuất kết quả
    base_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_dir = os.path.dirname(base_dir)

    img_path = os.path.join(base_dir, args.img)
    if not os.path.exists(img_path):
        img_path = os.path.join(workspace_dir, args.img)

    if not os.path.exists(img_path):
        print(f"[LỖI] Không tìm thấy file ảnh: {args.img}")
        return

    print(f"[1] Nạp ảnh đầu vào: {img_path}")
    image_bgr = cv2.imread(img_path)
    if image_bgr is None:
        print("[LỖI] cv2.imread không đọc được ảnh.")
        return

    orig_h, orig_w = image_bgr.shape[:2]
    print(f"    - Kích thước ảnh: {orig_w}x{orig_h} pixels, 3 kênh màu BGR.")

    output_dir = os.path.join(base_dir, "ket_qua_bai1")
    os.makedirs(output_dir, exist_ok=True)
    print(f"    - Thư mục lưu kết quả: {output_dir}")

    # Chuyển đổi sang ảnh xám phục vụ thuật toán Region Growing
    image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(output_dir, "00_anh_goc.jpg"), image_bgr)
    cv2.imwrite(os.path.join(output_dir, "00_anh_xam.jpg"), image_gray)

    # ==========================================================================
    # PHẦN A: PHÂN CỤM BẰNG THUẬT TOÁN K-MEANS (k = 3, 4, 6)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("A. THỰC HIỆN K-MEANS: PHÂN CỤM ẢNH THÀNH k CỤM MÀU (k = 3, 4, 6)")
    print("=" * 80)

    k_list = [3, 4, 6]
    kmeans_results = {}

    for k in k_list:
        print(f"\n[*] Đang phân cụm K-means với k = {k}...")
        seg_img, labels, centers = kmeans_phan_cum_opencv(image_bgr, k=k)
        kmeans_results[k] = {
            "seg_img": seg_img,
            "labels": labels,
            "centers": centers
        }

        # Lưu ảnh phân lớp tổng hợp (mỗi vùng thể hiện màu tâm cụm)
        file_tong_hop = os.path.join(output_dir, f"kmeans_k{k}_tong_hop.png")
        cv2.imwrite(file_tong_hop, seg_img)
        print(f"    [+] Đã lưu ảnh tổng hợp: {os.path.basename(file_tong_hop)}")

        # Lưu riêng từng lớp màu / từng vùng ra file riêng theo yêu cầu đề bài
        for cid in range(k):
            mask_cid = (labels == cid).astype(np.uint8) * 255
            # Ảnh trích xuất: giữ nguyên màu đối tượng trong cụm cid, nền màu đen
            vung_mau = cv2.bitwise_and(image_bgr, image_bgr, mask=mask_cid)

            file_mask = os.path.join(output_dir, f"kmeans_k{k}_lop_{cid + 1}_mask.png")
            file_vung = os.path.join(output_dir, f"kmeans_k{k}_lop_{cid + 1}_vung_mau.png")
            cv2.imwrite(file_mask, mask_cid)
            cv2.imwrite(file_vung, vung_mau)

        print(f"    [+] Đã xuất {k} file mask và {k} file vùng màu riêng cho từng lớp của k={k}.")

    # ==========================================================================
    # PHẦN B: PHÂN VÙNG BẰNG THUẬT TOÁN REGION GROWING (LAN TỎA VÙNG)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("B. THỰC HIỆN REGION GROWING: CHỌN 1-2 ĐIỂM HẠT GIỐNG VÀ PHÁT TRIỂN VÙNG")
    print("=" * 80)

    # Điểm hạt giống mặc định đại diện cho 2 vùng đặc trưng của bức ảnh biển:
    #   Seed 1: Bầu trời (phía trên: x = 300, y = 150)
    #   Seed 2: Mặt nước biển (x = 750, y = 520)
    default_seeds = [
        (300, 150, "Bầu trời (Sky)"),
        (750, 520, "Mặt nước biển (Sea)")
    ]

    seeds_to_run = default_seeds

    if args.interactive:
        print("\n[CHẾ ĐỘ TƯƠNG TÁC] Đang mở cửa sổ chọn hạt giống...")
        print("  - Vui lòng click chuột trái vào 1 hoặc 2 điểm trên ảnh.")
        print("  - Nhấn phím bất kỳ sau khi chọn xong để bắt đầu phát triển vùng.")
        global clicked_seeds
        clicked_seeds = []
        cv2.imshow("Chon Hat Giong (Click chuot trai)", image_bgr)
        cv2.setMouseCallback("Chon Hat Giong (Click chuot trai)", mouse_callback)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        if len(clicked_seeds) > 0:
            seeds_to_run = [(pt[0], pt[1], f"Điểm chọn chuột {idx+1}") for idx, pt in enumerate(clicked_seeds[:2])]
            print(f"  -> Đã nhận {len(seeds_to_run)} điểm từ người dùng.")
        else:
            print("  -> Không có điểm nào được click. Sử dụng các điểm mẫu mặc định.")
    else:
        print("[THÔNG BÁO] Chạy tự động với 2 điểm hạt giống mẫu chuẩn trên anh_bien.jpg:")
        for idx, (sx, sy, desc) in enumerate(default_seeds):
            print(f"  - Hạt giống {idx + 1}: Tọa độ (x={sx}, y={sy}) -> Đại diện: {desc}")
        print("  *(Để tự click chuột chọn điểm, chạy lại với cờ: python bai_1.py --interactive)*")

    threshold_T = 25  # Ngưỡng chênh lệch cường độ |cường độ - seed| < T (Slide 16-17)
    region_growing_results = []

    for i, (sx, sy, desc) in enumerate(seeds_to_run):
        print(f"\n[*] Đang phát triển vùng cho Hạt giống {i + 1}: {desc} tại (x={sx}, y={sy})...")
        seed_gray_val = int(image_gray[sy, sx])
        print(f"    - Mức xám tại hạt giống: {seed_gray_val}, Ngưỡng chênh lệch T = {threshold_T}")

        # Thực hiện mọc vùng (sử dụng thuật toán lan tỏa vùng)
        mask_region = region_growing_opencv(image_gray, (sx, sy), threshold=threshold_T)
        num_pixels = np.sum(mask_region == 255)
        print(f"    - Diện tích vùng mọc được: {num_pixels} pixels ({round(num_pixels / (orig_h * orig_w) * 100, 2)}% ảnh)")

        # Trích xuất ảnh phân vùng
        vung_trich_xuat = cv2.bitwise_and(image_bgr, image_bgr, mask=mask_region)

        # Tạo ảnh trực quan hóa: Đánh dấu vị trí Seed (chấm xanh lá) và viền đỏ bao quanh vùng mọc
        anh_overlay = image_bgr.copy()
        contours, _ = cv2.findContours(mask_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(anh_overlay, contours, -1, (0, 0, 255), 2)  # Vẽ viền đỏ
        cv2.circle(anh_overlay, (sx, sy), 9, (0, 255, 0), -1)       # Vẽ điểm Seed xanh lá
        cv2.circle(anh_overlay, (sx, sy), 11, (0, 0, 0), 2)

        # Lưu mỗi ảnh ra 1 file riêng theo đúng yêu cầu đề bài
        file_mask = os.path.join(output_dir, f"region_growing_seed{i + 1}_mask.png")
        file_trich_xuat = os.path.join(output_dir, f"region_growing_seed{i + 1}_trich_xuat.png")
        file_overlay = os.path.join(output_dir, f"region_growing_seed{i + 1}_overlay.png")

        cv2.imwrite(file_mask, mask_region)
        cv2.imwrite(file_trich_xuat, vung_trich_xuat)
        cv2.imwrite(file_overlay, anh_overlay)

        print(f"    [+] Đã lưu Mặt nạ phân vùng: {os.path.basename(file_mask)}")
        print(f"    [+] Đã lưu Ảnh vùng trích xuất: {os.path.basename(file_trich_xuat)}")
        print(f"    [+] Đã lưu Ảnh phủ viền & Seed: {os.path.basename(file_overlay)}")

        region_growing_results.append({
            "seed": (sx, sy),
            "desc": desc,
            "mask": mask_region,
            "extracted": vung_trich_xuat,
            "overlay": anh_overlay
        })

    # ==========================================================================
    # PHẦN C: SO SÁNH VÀ ĐÁNH GIÁ (SLIDE 17 - CHIA 2 MỤC RIÊNG BIỆT)
    # ==========================================================================
    danh_gia_noi_dung = """
================================================================================
                    C. SO SÁNH VÀ ĐÁNH GIÁ THUẬT TOÁN (SLIDE 17)
================================================================================

MỤC 1: SO SÁNH VỀ ĐỘ "MỊN" CỦA KẾT QUẢ PHÂN VÙNG
--------------------------------------------------------------------------------
1. Thuật toán K-Means:
   - Cơ chế: Gom cụm toàn cục dựa trên khoảng cách Euclid trên vector màu (R, G, B)
     hoặc mức xám giữa từng pixel với các tâm cụm C_k.
   - Đặc điểm độ "mịn":
     + K-means hoàn toàn KHÔNG xét đến vị trí tọa độ không gian (x, y) của pixel.
     + Vì vậy, nếu ảnh tự nhiên có vân kết cấu (texture như gợn sóng nước biển,
       mây trên trời, bãi cát), các pixel nhiễu cục bộ sẽ bị gán vào các cụm khác nhau,
       tạo nên hiện tượng "nhiễu muối tiêu", vùng phân chia có nhiều đốm lấm chấm
       và đường biên vi mô bị răng cưa, gồ ghề.
     + Tuy nhiên, trên bình diện toàn cục, bề mặt các mảng màu được lượng tử hóa phẳng
       đồng nhất về màu sắc.

2. Thuật toán Region Growing (Lan tỏa vùng):
   - Cơ chế: Bắt đầu từ điểm hạt giống Seed và phát triển lan tỏa qua các pixel lân cận
     (4-lân cận hoặc 8-lân cận) thỏa mãn |I(x, y) - I(seed)| <= T.
   - Đặc điểm độ "mịn":
     + Luôn đảm bảo TÍNH LIÊN THÔNG KHÔNG GIAN (Spatial Connectivity): Một pixel chỉ
       được kết nạp khi nó tiếp giáp trực tiếp với vùng đã mọc.
     + Kết quả là các vùng tạo thành KHỐI LIỀN MẠCH, không bị các đốm nhiễu rời rạc
       bên ngoài lọt vào. Biên của vùng mọc bao bọc trơn tru theo đường mức cường độ.

==> KẾT LUẬN MỤC 1:
    - Nếu xét về ĐỘ MỊN CỤC BỘ VÀ TÍNH LIỀN KHỐI HÌNH HỌC (Spatial Smoothness):
      --> REGION GROWING CHO KẾT QUẢ "MỊN" HƠN RÕ RỆT, vùng không bị đứt đoạn hay lấm tấm.
    - Nếu xét về ĐỘ PHẲNG MÀU SẮC TRÊN TOÀN DIỆN BỨC ẢNH:
      --> K-Means tạo ra các lớp màu phân cấp sắc gọn trên toàn khung hình.

--------------------------------------------------------------------------------
MỤC 2: ĐÁNH GIÁ VỀ MỨC ĐỘ PHỤ THUỘC VÀO THAM SỐ (k, SEED, NGƯỠNG T)
--------------------------------------------------------------------------------
1. Thuật toán K-Means:
   - Phụ thuộc vào tham số k (số lượng cụm cần chia, ví dụ k=3, 4, 6):
     + Khi thay đổi k, kết quả chỉ thay đổi về mức độ chi tiết phân lớp màu (k càng lớn,
       ảnh càng giữ được nhiều sắc thái màu trung gian).
     + Tâm khởi tạo có thể ngẫu nhiên nhưng thuật toán lặp qua toàn bộ hàng triệu pixel
       để cực tiểu hóa hàm khoảng cách toàn cục, và nhờ cơ chế chạy lặp nhiều lần
       (n_init = 10 trong cv2.kmeans) nên kết quả phân cụm rất ổn định và hội tụ tốt.

2. Thuật toán Region Growing:
   - PHỤ THUỘC RẤT NHẠY CẢM VÀO CẢ VỊ TRÍ HẠT GIỐNG (Seed) VÀ NGƯỠNG T:
     a) Điểm hạt giống (Seed):
        * Nếu chọn điểm seed rơi vào vùng nhiễu, vùng biên giao thoa, hoặc bóng râm,
          vùng mọc ra sẽ sai lệch hoàn toàn so với đối tượng mong muốn.
     b) Ngưỡng chênh lệch T (Threshold):
        * Nếu T quá nhỏ (ví dụ T < 10): Vùng bị dừng quá sớm, không bao trọn được đối tượng
          do sự biến thiên tự nhiên của ánh sáng.
        * Nếu T quá lớn (ví dụ T > 40): Xảy ra hiện tượng "TRÀN VÙNG" (Region Leakage),
          vùng mọc sẽ tràn qua các khe hở biên và nuốt trọn cả các đối tượng lân cận.

==> KẾT LUẬN MỤC 2:
    --> THUẬT TOÁN REGION GROWING PHỤ THUỘC NHIỀU VÀO THAM SỐ HƠN RẤT NHIỀU.
    Để sử dụng Region Growing hiệu quả đòi hỏi người dùng phải tinh chỉnh kỹ lưỡng
    đồng thời cả vị trí Seed và giá trị Ngưỡng T tương ứng với từng bức ảnh cụ thể.
================================================================================
"""
    print(danh_gia_noi_dung)

    # Ghi báo cáo ra file text
    file_bao_cao = os.path.join(output_dir, "danh_gia_so_sanh.txt")
    with open(file_bao_cao, "w", encoding="utf-8") as f:
        f.write(danh_gia_noi_dung)
    print(f"[+] Đã lưu văn bản đánh giá chi tiết: {file_bao_cao}")

    # ==========================================================================
    # PHẦN D: XUẤT ẢNH ĐỒ THỊ TỔNG HỢP SO SÁNH (MATPLOTLIB)
    # ==========================================================================
    print("\n[*] Đang tổng hợp biểu đồ so sánh thị giác giữa các phương pháp...")
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))

    # Hàng 1: Ảnh gốc & Kết quả K-Means
    axes[0, 0].imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Ảnh gốc (anh_bien.jpg)", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(kmeans_results[3]["seg_img"], cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("K-Means (k = 3 cụm)", fontsize=11, fontweight="bold")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(cv2.cvtColor(kmeans_results[4]["seg_img"], cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title("K-Means (k = 4 cụm)", fontsize=11, fontweight="bold")
    axes[0, 2].axis("off")

    axes[0, 3].imshow(cv2.cvtColor(kmeans_results[6]["seg_img"], cv2.COLOR_BGR2RGB))
    axes[0, 3].set_title("K-Means (k = 6 cụm)", fontsize=11, fontweight="bold")
    axes[0, 3].axis("off")

    # Hàng 2: Ảnh mức xám & Kết quả Region Growing
    axes[1, 0].imshow(image_gray, cmap="gray")
    axes[1, 0].set_title("Ảnh xám đầu vào Region Growing", fontsize=11, fontweight="bold")
    axes[1, 0].axis("off")

    if len(region_growing_results) >= 1:
        r1 = region_growing_results[0]
        axes[1, 1].imshow(cv2.cvtColor(r1["overlay"], cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title(f"RG: {r1['desc']} (Viền đỏ + Seed xanh)", fontsize=10, fontweight="bold")
        axes[1, 1].axis("off")

        axes[1, 2].imshow(cv2.cvtColor(r1["extracted"], cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title(f"RG: Trích xuất {r1['desc']}", fontsize=10, fontweight="bold")
        axes[1, 2].axis("off")

    if len(region_growing_results) >= 2:
        r2 = region_growing_results[1]
        axes[1, 3].imshow(cv2.cvtColor(r2["extracted"], cv2.COLOR_BGR2RGB))
        axes[1, 3].set_title(f"RG: Trích xuất {r2['desc']}", fontsize=10, fontweight="bold")
        axes[1, 3].axis("off")

    plt.suptitle("SO SÁNH KẾT QUẢ PHÂN VÙNG: K-MEANS VS. REGION GROWING (CHƯƠNG 6 - BÀI 1)",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    chart_file = os.path.join(output_dir, "so_sanh_tong_hop.png")
    plt.savefig(chart_file, dpi=180, bbox_inches="tight")
    print(f"[+] Đã lưu ảnh biểu đồ so sánh: {chart_file}")

    # ==========================================================================
    # HIỂN THỊ CỬA SỔ ẢNH (OPENCV & MATPLOTLIB)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("[*] ĐANG MỞ CỬA SỔ HIỂN THỊ ẢNH:")
    print("    - Cửa sổ Matplotlib: Bảng 8 ảnh so sánh tổng hợp K-Means & Region Growing.")
    print("    - Cửa sổ OpenCV: K-Means (k=3, 4, 6) và Region Growing.")
    print("    (Đóng cửa sổ ảnh hoặc nhấn phím bất kỳ trên bàn phím để kết thúc)")
    print("=" * 80)

    # Hiển thị OpenCV (thu nhỏ về 480p để hiển thị vừa màn hình)
    cv2.imshow("1. K-Means k=3 (Slide 10)", cv2.resize(kmeans_results[3]["seg_img"], (480, 360)))
    cv2.imshow("2. K-Means k=6 (Slide 10)", cv2.resize(kmeans_results[6]["seg_img"], (480, 360)))
    if len(region_growing_results) >= 1:
        cv2.imshow("3. Region Growing Seed 1 (Slide 16)", cv2.resize(region_growing_results[0]["overlay"], (480, 360)))

    # Hiển thị biểu đồ so sánh chi tiết Matplotlib
    plt.show()

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n" + "=" * 80)
    print(">>> ĐÃ HOÀN THÀNH TOÀN BỘ CÁC YÊU CẦU CỦA BÀI TẬP 1 - CHƯƠNG 6! <<<")
    print("=" * 80)


if __name__ == "__main__":
    main()
