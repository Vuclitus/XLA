import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Cấu hình hiển thị tiếng Việt UTF-8 cho console Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# PHẦN 1: CÁC CÔNG THỨC TOÁN HỌC CHƯƠNG 5 
# CÔNG THỨC 1: CHUYỂN ĐỔI ẢNH MÀU SANG ẢNH XÁM
#   Gray(x, y) = 0.299 * R(x, y) + 0.587 * G(x, y) + 0.114 * B(x, y)
def chuyen_anh_xam(anh_bgr):
    """Chuyển ảnh màu BGR sang ảnh xám bằng vòng lặp."""
    rows, cols = anh_bgr.shape[:2]
    anh_xam = np.zeros((rows, cols), dtype=np.float32)
    for i in range(rows):
        for j in range(cols):
            b = float(anh_bgr[i, j, 0])
            g = float(anh_bgr[i, j, 1])
            r = float(anh_bgr[i, j, 2])
            anh_xam[i, j] = 0.299 * r + 0.587 * g + 0.114 * b
    return anh_xam
# CÔNG THỨC 2: THU PHÓNG ẢNH VỀ 256x256 BẰNG LẤY MẪU CHỈ SỐ MA TRẬN
def resize_256(anh):
    """Chuyển kích thước ảnh về đúng 256x256 ."""
    h, w = anh.shape[:2]
    r_idx = np.linspace(0, h - 1, 256).astype(int)
    c_idx = np.linspace(0, w - 1, 256).astype(int)
    if anh.ndim == 2:
        return anh[r_idx[:, None], c_idx]
    return anh[r_idx[:, None], c_idx, :]
# CÔNG THỨC 3: PHÉP TÍCH CHẬP 2D TRÊN MIỀN KHÔNG GIAN (2D CONVOLUTION)
#   R(x, y) = sum_{u=-k}^k sum_{v=-k}^k f(x + u, y + v) * K(u + k, v + k)
#   Xử lý biên ảnh: Dùng viền đệm số 0 (Zero-padding) quanh ảnh.
#     - Mặt nạ 3x3: pad = 1 (mỗi phía thêm 1 pixel)
#     - Mặt nạ 5x5: pad = 2 (mỗi phía thêm 2 pixel)
def tich_chap_2d(anh_xam, kernel):
    """
    Thực hiện phép tích chập không gian 2D bằng vòng lặp FOR.
    """
    k_size = kernel.shape[0]
    pad = k_size // 2

    # Thêm viền đệm bằng 0 quanh ảnh để xử lý biên
    padded = np.pad(anh_xam, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
    rows, cols = anh_xam.shape
    ket_qua = np.zeros((rows, cols), dtype=np.float32)

    # Duyệt từng pixel và nhân chập với mặt nạ
    for i in range(rows):
        for j in range(cols):
            vung_anh = padded[i : i + k_size, j : j + k_size]
            ket_qua[i, j] = np.sum(vung_anh * kernel)

    return ket_qua

# CÔNG THỨC 4: BỘ LỌC TÌM BIÊN SOBEL (GRADIENT - ĐẠO HÀM BẬC 1)
#   1. Đạo hàm theo trục ngang (biên dọc):  Gx = f * Hx
#   2. Đạo hàm theo trục dọc (biên ngang):  Gy = f * Hy
#   3. Biên độ Gradient tổng hợp:           G  = sqrt(Gx^2 + Gy^2)
#   4. Chuẩn hóa hiển thị về [0, 255]:      G_norm = (G / max(G)) * 255
def bo_loc_sobel(anh_xam, Hx, Hy):
    """
    Tìm biên bằng toán tử Sobel:
    Tính riêng đạo hàm Gx, Gy, sau đó tính biên độ tổng hợp G và chuẩn hóa.
    """
    Gx = tich_chap_2d(anh_xam, Hx)
    Gy = tich_chap_2d(anh_xam, Hy)
    G = np.sqrt(Gx**2 + Gy**2)

    # Chuẩn hóa độ lớn gradient về dải mức xám [0, 255]
    g_max = G.max()
    G_norm = ((G / g_max) * 255.0).astype(np.uint8) if g_max > 0 else np.zeros_like(G, dtype=np.uint8)
    return Gx, Gy, G_norm

# CÔNG THỨC 5: BỘ LỌC TÌM BIÊN LAPLACE (ĐẠO HÀM BẬC 2 VÔ HƯỚNG)
#   Toán tử Laplace đo sự biến thiên bậc 2 theo mọi hướng (đẳng hướng):
#       Laplacian(f) = d^2(f)/dx^2 + d^2(f)/dy^2  =>  L_out = f * L
#   Chuẩn hóa hiển thị về [0, 255]:
#       L_norm = (|L_out| / max(|L_out|)) * 255
def bo_loc_laplace(anh_xam, kernel_L):
    """
    Tìm biên bằng toán tử Laplace:
    Nhân chập với ma trận L, lấy trị tuyệt đối và chuẩn hóa về [0, 255].
    """
    L_out = tich_chap_2d(anh_xam, kernel_L)
    L_abs = np.abs(L_out)

    # Chuẩn hóa về [0, 255]
    l_max = L_abs.max()
    L_norm = ((L_abs / l_max) * 255.0).astype(np.uint8) if l_max > 0 else np.zeros_like(L_abs, dtype=np.uint8)
    return L_norm

# PHẦN 2: KHAI BÁO CÁC MẶT NẠ 3x3 VÀ 5x5 THEO ĐÚNG ĐỀ BÀI
# --- MẶT NẠ SOBEL 3x3 ---
Hx_3 = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

Hy_3 = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float32)

# --- MẶT NẠ SOBEL 5x5 ---
Hx_5 = np.array([
    [-5,  -4, 0,  4,  5],
    [-8, -10, 0, 10,  8],
    [-10,-20, 0, 20, 10],
    [-8, -10, 0, 10,  8],
    [-5,  -4, 0,  4,  5]
], dtype=np.float32)

Hy_5 = np.array([
    [-5,  -8, -10,  -8, -5],
    [-4, -10, -20, -10, -4],
    [ 0,   0,   0,   0,  0],
    [ 4,  10,  20,  10,  4],
    [ 5,   8,  10,   8,  5]
], dtype=np.float32)

# --- MẶT NẠ LAPLACE 3x3 ---
L_3 = np.array([
    [ 0, -1,  0],
    [-1,  4, -1],
    [ 0, -1,  0]
], dtype=np.float32)

# --- MẶT NẠ LAPLACE 5x5 ---
L_5 = np.array([
    [ 0,  0, -1,  0,  0],
    [ 0, -1, -2, -1,  0],
    [-1, -2, 16, -2, -1],
    [ 0, -1, -2, -1,  0],
    [ 0,  0, -1,  0,  0]
], dtype=np.float32)

# PHẦN 3: HÀM SO SÁNH VÀ ĐÁNH GIÁ KẾT QUẢ KHOA HỌC 
def in_bang_so_sanh():
    """In bảng so sánh, đánh giá khoa học giữa mặt nạ 3x3 và 5x5."""
    so_sanh = """
========================================================================================
            BẢNG SO SÁNH & ĐÁNH GIÁ KẾT QUẢ TÌM BIÊN: MẶT NẠ 3x3 VS 5x5
========================================================================================
TIÊU CHÍ             MẶT NẠ 3x3 (SOBEL / LAPLACE)      MẶT NẠ 5x5 (SOBEL / LAPLACE)
1. Phạm vi lân cận   Vùng 3x3 nhỏ (9 phần tử)          Vùng 5x5 rộng lớn hơn (25 phần tử)
2. Độ dày nét biên   Đường biên MẢNH, chi tiết nhỏ      Đường biên DÀY, rõ ràng, liền mạch
3. Khả năng lọc nhiễu Dễ bị ảnh hưởng bởi nhiễu li ti   KHÁNG NHIỄU TỐT HƠN NHIỀU (Smooth)
4. Độ nổi bật biên   Nhạy với mọi chi tiết nhỏ         Tập trung làm nổi bật BIÊN CHÍNH,
                                                       loại bỏ bớt gợn sóng/vân hạt phụ
5. Trọng số mặt nạ   Hệ số nhỏ (tối đa +/-2)           Hệ số lớn (+/-10, +/-20, tâm 16)
                                                       tạo lực dốc gradient rất mạnh
KẾT LUẬN:
- Mặt nạ Sobel 3x3 thích hợp tìm biên chi tiết, sắc nét trong ảnh ít nhiễu.
- Mặt nạ Sobel 5x5 tối ưu khi ảnh có kết cấu phức tạp, có nhiễu hoặc cần trích xuất
  khung viền tổng thể, đường bao đối tượng chính liên tục và ổn định.
"""
    print(so_sanh)
# PHẦN 4: HÀM CHÍNH - THỰC THI TOÀN BỘ BÀI TẬP 1 CHƯƠNG 5
def main():
    print("=" * 80)
    print("BÀI TẬP 1 - CHƯƠNG 5: PHÁT HIỆN BIÊN BẰNG BỘ LỌC SOBEL VÀ LAPLACE (3x3 vs 5x5)")
    print("=" * 80)

    # THAO TÁC 1: ĐỌC ẢNH MÀU VÀ CHUYỂN KÍCH THƯỚC VỀ 256x256
    file_anh = "anh_bien.jpg" if os.path.exists("anh_bien.jpg") else "bien_xanh.jpg"
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        file_anh = sys.argv[1]

    print(f"\n[1] Đang đọc file ảnh màu: '{file_anh}'...")
    anh_goc = cv2.imread(file_anh)
    if anh_goc is None:
        print(f"Lỗi: Không tìm thấy ảnh '{file_anh}'!")
        return

    # Chuyển kích thước về 256x256 theo đúng đề bài
    anh_256 = resize_256(anh_goc)
    print(f"-> Kích thước ban đầu: {anh_goc.shape[1]}x{anh_goc.shape[0]}")
    print(f"-> Đã chuyển kích thước về: {anh_256.shape[1]}x{anh_256.shape[0]} (256x256)")

    # Chuyển sang ảnh xám để thực hiện tìm biên
    print("-> Đang chuyển sang ảnh xám f(x, y) bằng công thức Gray = 0.299*R + 0.587*G + 0.114*B...")
    anh_xam = chuyen_anh_xam(anh_256)

    # THAO TÁC 2: TÌM BIÊN VỚI BỘ LỌC SOBEL (MẶT NẠ 5x5 VÀ 3x3)
    print("\n[2] Đang áp dụng bộ lọc SOBEL bằng vòng lặp FOR:")
    print("   2.1 Tính Sobel 3x3 (Hx_3, Hy_3)...")
    Gx_3, Gy_3, G_sobel_3 = bo_loc_sobel(anh_xam, Hx_3, Hy_3)

    print("   2.2 Tính Sobel 5x5 (Hx_5, Hy_5)...")
    Gx_5, Gy_5, G_sobel_5 = bo_loc_sobel(anh_xam, Hx_5, Hy_5)
    print("-> Hoàn thành tính toán Sobel 3x3 và Sobel 5x5.")

    # THAO TÁC 3: TÌM BIÊN VỚI BỘ LỌC LAPLACE (MẶT NẠ 5x5 VÀ 3x3)
    print("\n[3] Đang áp dụng bộ lọc LAPLACE bằng vòng lặp FOR:")
    print("   3.1 Tính Laplace 3x3 (L_3)...")
    G_laplace_3 = bo_loc_laplace(anh_xam, L_3)

    print("   3.2 Tính Laplace 5x5 (L_5)...")
    G_laplace_5 = bo_loc_laplace(anh_xam, L_5)
    print("-> Hoàn thành tính toán Laplace 3x3 và Laplace 5x5.")

    # In nhận xét so sánh khoa học ra màn hình console
    in_bang_so_sanh()

    # PHẦN ĐỒ HỌA: VẼ 2 CỬA SỔ KẾT QUẢ TRỰC QUAN
    # HÌNH 1: CHI TIẾT BỘ LỌC SOBEL - TRỌNG TÂM ĐỀ BÀI (SO SÁNH 3x3 VS 5x5)
    # Gồm: Ảnh xám gốc, Gx (dọc), Gy (ngang), G (tổng hợp) của 3x3 và 5x5
    print("\n[Đồ họa 1] Đang vẽ Figure 1: Chi tiết bộ lọc Sobel (3x3 vs 5x5)...")
    fig1, axes1 = plt.subplots(2, 3, figsize=(14, 9), facecolor="white")
    plt.suptitle("BÀI TẬP 1 (CHƯƠNG 5): SO SÁNH BỘ LỌC SOBEL 3x3 VÀ SOBEL 5x5",
                 fontsize=13, fontweight="bold", y=0.98)

    # Hàng 1: Sobel 3x3
    axes1[0, 0].imshow(np.abs(Gx_3), cmap="gray")
    axes1[0, 0].set_title("Sobel 3x3 - Hướng X (Biên dọc)\n|Gx| = |f * Hx_3|", fontsize=10.5, fontweight="bold")
    axes1[0, 0].axis("off")

    axes1[0, 1].imshow(np.abs(Gy_3), cmap="gray")
    axes1[0, 1].set_title("Sobel 3x3 - Hướng Y (Biên ngang)\n|Gy| = |f * Hy_3|", fontsize=10.5, fontweight="bold")
    axes1[0, 1].axis("off")

    axes1[0, 2].imshow(G_sobel_3, cmap="gray")
    axes1[0, 2].set_title("SOBEL 3x3: Biên tổng hợp G\nG = sqrt(Gx^2 + Gy^2)", fontsize=10.5, fontweight="bold", color="darkred")
    axes1[0, 2].axis("off")

    # Hàng 2: Sobel 5x5
    axes1[1, 0].imshow(np.abs(Gx_5), cmap="gray")
    axes1[1, 0].set_title("Sobel 5x5 - Hướng X (Biên dọc)\n|Gx| = |f * Hx_5|", fontsize=10.5, fontweight="bold")
    axes1[1, 0].axis("off")

    axes1[1, 1].imshow(np.abs(Gy_5), cmap="gray")
    axes1[1, 1].set_title("Sobel 5x5 - Hướng Y (Biên ngang)\n|Gy| = |f * Hy_5|", fontsize=10.5, fontweight="bold")
    axes1[1, 1].axis("off")

    axes1[1, 2].imshow(G_sobel_5, cmap="gray")
    axes1[1, 2].set_title("SOBEL 5x5: Biên tổng hợp G (ĐỀ BÀI)\nNét biên dày & kháng nhiễu vượt trội",
                          fontsize=10.5, fontweight="bold", color="darkblue")
    axes1[1, 2].axis("off")

    fig1.tight_layout()
    fig1.subplots_adjust(top=0.90, hspace=0.25, wspace=0.15)
    file_fig1 = "ket_qua_sobel_3x3_vs_5x5.png"
    fig1.savefig(file_fig1, dpi=200, bbox_inches="tight")
    print(f"-> Đã lưu Figure 1 vào file: '{file_fig1}'")
    # HÌNH 2: TỔNG THỂ SO SÁNH CẢ 2 BỘ LỌC SOBEL VÀ LAPLACE (3x3 VS 5x5)
    # Lưới 2 hàng x 3 cột:
    #   [Ảnh màu gốc 256x256]   [Sobel 3x3]   [Sobel 5x5]
    #   [Ảnh xám f(x, y)]       [Laplace 3x3] [Laplace 5x5]
    print("\n[Đồ họa 2] Đang vẽ Figure 2: Tổng hợp so sánh Sobel & Laplace (3x3 vs 5x5)...")
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 9.5), facecolor="white")
    plt.suptitle("BÀI TẬP 1 (CHƯƠNG 5): BẢNG TỔNG HỢP SO SÁNH TÌM BIÊN (MẶT NẠ 3x3 VS 5x5)",
                 fontsize=13, fontweight="bold", y=0.98)

    # Ô (0, 0): Ảnh màu gốc 256x256
    axes2[0, 0].imshow(cv2.cvtColor(anh_256, cv2.COLOR_BGR2RGB))
    axes2[0, 0].set_title(f"1. Ảnh màu tự nhiên\n({anh_256.shape[1]}x{anh_256.shape[0]})", fontsize=11, fontweight="bold")
    axes2[0, 0].axis("off")

    # Ô (0, 1): Sobel 3x3
    axes2[0, 1].imshow(G_sobel_3, cmap="gray")
    axes2[0, 1].set_title("2. Biên Sobel 3x3\n(Nét mảnh, bắt chi tiết nhỏ)", fontsize=11, fontweight="bold", color="darkred")
    axes2[0, 1].axis("off")

    # Ô (0, 2): Sobel 5x5
    axes2[0, 2].imshow(G_sobel_5, cmap="gray")
    axes2[0, 2].set_title("3. Biên Sobel 5x5 (Theo đề bài)\n(Nét đậm, kháng nhiễu tốt)", fontsize=11, fontweight="bold", color="darkblue")
    axes2[0, 2].axis("off")

    # Ô (1, 0): Ảnh xám 256x256
    axes2[1, 0].imshow(anh_xam, cmap="gray")
    axes2[1, 0].set_title("4. Ảnh xám f(x, y)\n(Đầu vào tìm biên)", fontsize=11, fontweight="bold")
    axes2[1, 0].axis("off")

    # Ô (1, 1): Laplace 3x3
    axes2[1, 1].imshow(G_laplace_3, cmap="gray")
    axes2[1, 1].set_title("5. Biên Laplace 3x3\n(Đạo hàm bậc 2 mặt nạ 3x3)", fontsize=11, fontweight="bold", color="darkred")
    axes2[1, 1].axis("off")

    # Ô (1, 2): Laplace 5x5
    axes2[1, 2].imshow(G_laplace_5, cmap="gray")
    axes2[1, 2].set_title("6. Biên Laplace 5x5 (Theo đề bài)\n(Mặt nạ 5x5 làm nổi rõ khung viền)", fontsize=11, fontweight="bold", color="darkblue")
    axes2[1, 2].axis("off")

    fig2.tight_layout()
    fig2.subplots_adjust(top=0.90, hspace=0.25, wspace=0.15)
    file_fig2 = "ket_qua_so_sanh_sobel_laplace.png"
    fig2.savefig(file_fig2, dpi=200, bbox_inches="tight")
    print(f"-> Đã lưu Figure 2 vào file: '{file_fig2}'")

    # Lưu các file ảnh kết quả riêng lẻ vào thư mục
    thu_muc = "ket_qua_chuong5"
    os.makedirs(thu_muc, exist_ok=True)
    cv2.imwrite(os.path.join(thu_muc, "1_anh_goc_256.png"), anh_256)
    cv2.imwrite(os.path.join(thu_muc, "2_anh_xam_256.png"), anh_xam.astype(np.uint8))
    cv2.imwrite(os.path.join(thu_muc, "3_sobel_3x3.png"), G_sobel_3)
    cv2.imwrite(os.path.join(thu_muc, "4_sobel_5x5.png"), G_sobel_5)
    cv2.imwrite(os.path.join(thu_muc, "5_laplace_3x3.png"), G_laplace_3)
    cv2.imwrite(os.path.join(thu_muc, "6_laplace_5x5.png"), G_laplace_5)
    print(f"-> Đã xuất 6 file ảnh kết quả độc lập vào thư mục: '{thu_muc}/'")

    print("\nĐang mở các cửa sổ đồ họa hiển thị...")
    plt.show()
    print("=" * 80)
    print("HOÀN THÀNH BÀI TẬP 1 CHƯƠNG 5!")
    print("=" * 80)


if __name__ == "__main__":
    main()
