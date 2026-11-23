import os
import sys
import argparse
import numpy as np
import cv2

THRESHOLD = 30       # Ngưỡng độ lệch chuẩn
MIN_SIZE  = 16       # Kích thước khối nhỏ nhất dừng phân chia cây tứ phân

temp_cache = os.path.join(os.environ.get("TEMP", "C:/Temp"), "matplotlib_cache")
os.makedirs(temp_cache, exist_ok=True)
os.environ["MPLCONFIGDIR"] = temp_cache

import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# PHẦN 1: CÁC CÔNG THỨC TOÁN HỌC CÂY TỨ PHÂN TRÊN ẢNH MÀU

# CÔNG THỨC 1: ĐỘ LỆCH CHUẨN ĐỒNG NHẤT MÀU SẮC 
#   Tính độ phân tán trung bình của 3 kênh màu (B, G, R) trong vùng:
#       sigma = mean( [sigma_B, sigma_G, sigma_R] )
#   Điều kiện: sigma < threshold  --> Vùng đồng nhất (True)
def is_homogeneous_color(region, threshold=18):
    """
    Kiểm tra tính đồng nhất của một vùng ảnh màu dựa trên độ lệch chuẩn.
    """
    if region.size == 0:
        return True
    stddev_channels = np.std(region, axis=(0, 1))
    return np.mean(stddev_channels) < threshold


# CÔNG THỨC 2: PHÂN CHIA ĐỆ QUY CÂY TỨ PHÂN 
#   Mỗi vùng không đồng nhất Ri được chia đều thành 4 vùng con:
#       Ri -> {R_top_left, R_top_right, R_bottom_left, R_bottom_right}
def quadtree_color(image, x, y, width, height, threshold=18, min_size=16):
    """
    Phân lớp ảnh màu theo cấu trúc cây tứ phân dựa trên tính đồng nhất.
    """
    region = image[y : y + height, x : x + width]

    # Điều kiện dừng đệ quy
    if is_homogeneous_color(region, threshold) or width <= min_size or height <= min_size:
        return [(x, y, width, height)]

    half_width = width // 2
    half_height = height // 2

    w1, w2 = half_width, width - half_width
    h1, h2 = half_height, height - half_height

    top_left = quadtree_color(image, x, y, w1, h1, threshold, min_size)
    top_right = quadtree_color(image, x + w1, y, w2, h1, threshold, min_size)
    bottom_left = quadtree_color(image, x, y + h1, w1, h2, threshold, min_size)
    bottom_right = quadtree_color(image, x + w1, y + h1, w2, h2, threshold, min_size)

    return top_left + top_right + bottom_left + bottom_right

# PHẦN 2: TÁI TẠO VÀ TRÍCH XUẤT CÁC ẢNH KẾT QUẢ

def tao_anh_luoi_quadtree_mau(image_color, regions, threshold, highlight_box=None):
    """
    Ảnh 2: Vẽ khung chữ nhật màu xanh lá cây trực tiếp trên ảnh màu,
    đồng thời hiển thị BẢNG CẬP NHẬT THRESHOLD VÀ SỐ VÙNG trên ảnh kết quả.
    Nếu có highlight_box (ô vùng da chọn ở Ảnh 4), vẽ viền vàng nổi bật ô này.
    """
    output = image_color.copy()
    for (x, y, w, h) in regions:
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 1)

    # Đánh dấu ô vùng da được chọn cho Ảnh 4 bằng viền vàng nổi bật
    if highlight_box is not None:
        hx, hy, hw, hh = highlight_box
        cv2.rectangle(output, (hx, hy), (hx + hw, hy + hh), (0, 255, 255), 3)  # Viền vàng dày
        cv2.putText(output, "O vung 4", (hx, max(hy - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Hiển thị bảng thông số Threshold và Số lượng vùng phân chia tự động cập nhật
    num_regions = len(regions)
    cv2.rectangle(output, (20, 20), (470, 95), (0, 0, 0), -1)          # Nền đen
    cv2.rectangle(output, (20, 20), (470, 95), (0, 255, 0), 2)          # Viền xanh lá
    cv2.putText(output, f"Threshold: {threshold}", (35, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(output, f"So vung: {num_regions}", (35, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    return output

def tao_anh_tai_tao_quadtree(image_color, regions):
    """
    Ảnh 3: Tất cả các pixel trong vùng nhận giá trị màu trung bình của vùng đó.
    """
    output = np.zeros_like(image_color)
    for (x, y, w, h) in regions:
        patch = image_color[y : y + h, x : x + w]
        mean_bgr = np.mean(patch, axis=(0, 1)).astype(np.uint8)
        output[y : y + h, x : x + w] = mean_bgr
    return output


def trich_xuat_duy_nhat_1_o_vung_da(image_color, regions):
    """
    Ảnh 4: CHỈ LẤY ẢNH Ở TRONG DUY NHẤT 1 Ô VÙNG THUỘC VÙNG DA MẶT LENA:
    - Tìm kiếm trong danh sách các ô vùng lá của QuadTree nằm tại khu vực da mặt (cheek / face).
    - Lựa chọn 1 ô vùng đại diện rõ ràng nhất.
    - Cắt đúng duy nhất ô vùng đó ra thành 1 file riêng.
    """
    # Khu vực da mặt của Lena trên ảnh 1024x1024: x khoảng 460..640, y khoảng 500..680
    face_regions = [r for r in regions if 460 <= r[0] <= 640 and 500 <= r[1] <= 680]

    if face_regions:
        # Chọn ô vùng có diện tích lớn và nằm gần trung tâm má mặt Lena
        selected_box = max(face_regions, key=lambda b: (b[2] * b[3], -abs(b[0] - 540)))
    else:
        # Mặc định lấy ô gần tọa độ da mặt nhất nếu không có ô hoàn toàn nằm trong khoảng
        selected_box = min(regions, key=lambda b: abs(b[0] - 540) + abs(b[1] - 560))

    bx, by, bw, bh = selected_box

    # Cắt duy nhất 1 ô vùng này từ ảnh màu
    anh_1_o_vung = image_color[by : by + bh, bx : bx + bw].copy()

    return anh_1_o_vung, selected_box

# CHƯƠNG TRÌNH CHÍNH
def main():
    parser = argparse.ArgumentParser(description="Chương 6 - Bài 3: Phân vùng cây tứ phân QuadTree")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help=f"Ngưỡng độ lệch chuẩn (Mặc định: {THRESHOLD})")
    parser.add_argument("--min_size", type=int, default=MIN_SIZE,
                        help=f"Kích thước ô nhỏ nhất (Mặc định: {MIN_SIZE})")
    args = parser.parse_args()

    # Sử dụng ngưỡng đã cấu hình hoặc truyền từ tham số dòng lệnh
    current_threshold = args.threshold
    current_min_size = args.min_size

    print("=" * 80)
    print("      CHƯƠNG TRÌNH XỬ LÝ ẢNH - CHƯƠNG 6: PHÂN VÙNG (PHÂN LỚP) ẢNH")
    print(f"       BÀI TẬP ÁP DỤNG 3: THUẬT TOÁN QUADTREE (THRESHOLD = {current_threshold})")
    print("=" * 80)

    # 1. Đường dẫn ảnh và tạo thư mục kết quả
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_name = "lena.jpg"
    img_path = os.path.join(base_dir, img_name)

    if not os.path.exists(img_path):
        img_path = os.path.join(os.path.dirname(base_dir), img_name)

    if not os.path.exists(img_path):
        print(f"[LỖI] Không tìm thấy ảnh: {img_name}")
        return

    print(f"[1] Đang nạp ảnh: {img_path}")
    orig_img = cv2.imread(img_path)
    if orig_img is None:
        print("[LỖI] cv2.imread không đọc được ảnh.")
        return

    # Chuẩn hóa kích thước 1024x1024 pixel trên ảnh màu (hoàn toàn không dùng ảnh xám)
    target_size = (1024, 1024)
    image_color = cv2.resize(orig_img, target_size, interpolation=cv2.INTER_CUBIC)
    print(f"    - Kích thước ảnh màu chuẩn hóa: {image_color.shape[1]}x{image_color.shape[0]} pixels.")

    output_dir = os.path.join(base_dir, "ket_qua_bai3")
    os.makedirs(output_dir, exist_ok=True)
    print(f"    - Thư mục lưu kết quả: {output_dir}")

    # 2. PHÂN LỚP CÂY TỨ PHÂN QUADTREE TRÊN ẢNH MÀU
    print(f"\n[2] Phân chia QuadTree với THRESHOLD = {current_threshold} (Min size = {current_min_size})...")

    regions = quadtree_color(image_color, 0, 0, target_size[0], target_size[1],
                             threshold=current_threshold, min_size=current_min_size)
    num_regions = len(regions)
    print(f"    -> ĐÃ TỰ ĐỘNG CẬP NHẬT: Số lượng ô vùng = {num_regions} tương ứng với Threshold = {current_threshold}.")

    # 3. TẠO 4 ẢNH KẾT QUẢ THEO YÊU CẦU:
    #    1. Ảnh gốc màu (1024x1024)
    #    2. Ảnh lưới QuadTree màu (Hiển thị rõ Threshold và Số vùng)
    #    3. Ảnh tái tạo QuadTree (Lượng tử hóa màu theo từng khối)
    #    4. Ảnh trong duy nhất 1 ô vùng da (Single Block / Cell)
    print("\n[3] Đang xử lý 4 ảnh kết quả...")

    # 1. Ảnh gốc màu
    anh_1_goc = image_color

    # 4. Trích xuất duy nhất 1 ô vùng da trước để lấy tọa độ highlight lên ảnh 2
    anh_4_o_vung, single_box = trich_xuat_duy_nhat_1_o_vung_da(image_color, regions)
    bx, by, bw, bh = single_box
    print(f"    - Ảnh 4: Đã lấy duy nhất 1 ô vùng da tại tọa độ: (x={bx}, y={by}), kích thước {bw}x{bh} px.")

    # 2. Ảnh lưới QuadTree màu (vẽ bảng số vùng + threshold tự động cập nhật, đánh dấu ô vùng 4)
    anh_2_luoi = tao_anh_luoi_quadtree_mau(image_color, regions, current_threshold, highlight_box=single_box)

    # 3. Ảnh tái tạo màu QuadTree (Slide 22)
    anh_3_tai_tao = tao_anh_tai_tao_quadtree(image_color, regions)

    # 4. LƯU TỪNG ẢNH RA TỪNG FILE RIÊNG
    print("\n[4] Lưu 4 ảnh kết quả ra từng file riêng biệt:")

    file_1 = os.path.join(output_dir, "01_anh_goc_mau.png")
    file_2 = os.path.join(output_dir, "02_anh_luoi_quadtree_mau.png")
    file_3 = os.path.join(output_dir, "03_anh_tai_tao_quadtree.png")
    file_4 = os.path.join(output_dir, "04_anh_1_o_vung_da.png")

    cv2.imwrite(file_1, anh_1_goc)
    cv2.imwrite(file_2, anh_2_luoi)
    cv2.imwrite(file_3, anh_3_tai_tao)
    cv2.imwrite(file_4, anh_4_o_vung)

    print(f"    [+] 1. Đã lưu: {os.path.basename(file_1)}")
    print(f"    [+] 2. Đã lưu: {os.path.basename(file_2)} (Hiển thị Threshold = {current_threshold}, Số vùng = {num_regions})")
    print(f"    [+] 3. Đã lưu: {os.path.basename(file_3)}")
    print(f"    [+] 4. Đã lưu: {os.path.basename(file_4)} (Duy nhất 1 ô vùng da: {bw}x{bh} px)")

    # 5. CĂN CHỈNH ĐẸP CHUẨN BIỂU ĐỒ MATPLOTLIB (1 HÀNG x 4 CỘT)
    print("\n[5] Đang tạo biểu đồ trực quan hóa tổng hợp 4 ảnh màu...")
    fig, axes = plt.subplots(1, 4, figsize=(21, 6.0))

    titles = [
        "1. Ảnh gốc màu (1024x1024)",
        f"2. Lưới QuadTree màu\n(Số vùng: {num_regions} | Threshold: {current_threshold})",
        "3. Ảnh tái tạo QuadTree\n(Màu trung bình từng khối - Slide 22)",
        f"4. Ảnh trong 1 ô vùng da\n(Ô tọa độ: x={bx}, y={by} | {bw}x{bh} px)"
    ]

    images_to_show = [anh_1_goc, anh_2_luoi, anh_3_tai_tao, anh_4_o_vung]

    for i in range(4):
        axes[i].imshow(cv2.cvtColor(images_to_show[i], cv2.COLOR_BGR2RGB))
        axes[i].set_title(titles[i], fontsize=11.5, fontweight="bold", pad=10)
        axes[i].axis("off")

    plt.suptitle(f"KẾT QUẢ PHÂN VÙNG QUADTREE (CHƯƠNG 6 - BÀI 3) [THRESHOLD = {current_threshold} | TỔNG {num_regions} VÙNG]",
                 fontsize=14.5, fontweight="bold", y=0.98)

    # Căn lề chuẩn chỉ tuyệt đối không chồng chéo chữ
    plt.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04, wspace=0.14)

    chart_file = os.path.join(output_dir, "so_sanh_quadtree.png")
    plt.savefig(chart_file, dpi=200, bbox_inches="tight")
    print(f"[+] Đã lưu biểu đồ tổng hợp: {chart_file}")

    # 6. HIỂN THỊ CÁC CỬA SỔ ẢNH (XẾP THẲNG HÀNG, KHÔNG CHỒNG ĐÈ)

    print("\n" + "=" * 80)
    print(f"[*] ĐANG HIỂN THỊ CỬA SỔ 4 ẢNH KẾT QUẢ (THRESHOLD = {current_threshold}):")
    print(f"    - Ảnh 2 tự động cập nhật: Threshold = {current_threshold}, Số vùng = {num_regions}.")
    print(f"    - Ảnh 4 hiển thị duy nhất 1 ô vùng da mặt tại ({bx}, {by}, {bw}x{bh}).")
    print("    (Đóng cửa sổ hoặc nhấn phím bất kỳ trên bàn phím để kết thúc)")
    print("=" * 80)

    win_names = [
        "1. Anh goc mau",
        f"2. Luoi QuadTree (Threshold={current_threshold}, {num_regions} vung)",
        "3. Anh tai tao QuadTree",
        f"4. Anh 1 o vung da ({bw}x{bh} px)"
    ]

    # Kích thước mỗi cửa sổ 320x320, xếp đều cạnh nhau: 30, 360, 690, 1020
    x_positions = [30, 360, 690, 1020]
    for i in range(4):
        cv2.namedWindow(win_names[i], cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_names[i], 320, 320)
        cv2.moveWindow(win_names[i], x_positions[i], 60)
        cv2.imshow(win_names[i], cv2.resize(images_to_show[i], (320, 320)))

    # Mở cửa sổ biểu đồ Matplotlib
    plt.show()

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n" + "=" * 80)
    print(f">>> ĐÃ HOÀN THÀNH TẤT CẢ YÊU CẦU BÀI TẬP 3 (THRESHOLD = {current_threshold})! <<<")
    print("=" * 80)

if __name__ == "__main__":
    main()