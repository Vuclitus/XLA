import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Cấu hình UTF-8 cho console Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ==============================================================================
# PHẦN 1: CÁC CÔNG THỨC TOÁN HỌC TRONG MIỀN TẦN SỐ (SLIDE 50 - 54)
# ==============================================================================

# ------------------------------------------------------------------------------
# CÔNG THỨC 1: MA TRẬN KHOẢNG CÁCH EUCLID D(u, v) ĐẾN TÂM PHỔ (u0, v0)
#
#   Tâm phổ tần số (sau khi dịch tâm fftshift):
#       u0 = M / 2,   v0 = N / 2
#
#   Khoảng cách Euclid từ điểm tần số (u, v) đến tâm (u0, v0):
#       D(u, v) = sqrt( (u - u0)^2 + (v - v0)^2 )
#
#   Trong đó:
#       + M, N  : Kích thước ma trận ảnh (số hàng, số cột)
#       + u, v  : Tọa độ tần số (u in [0, M-1], v in [0, N-1])
#       + D(u,v): Tần số càng gần tâm thì giá trị D càng nhỏ (tần số thấp),
#                 càng xa tâm thì D càng lớn (tần số cao).
# ------------------------------------------------------------------------------
def tinh_ma_tran_khoang_cach(M, N):
    u = np.arange(M) - M / 2.0
    v = np.arange(N) - N / 2.0
    U, V = np.meshgrid(u, v, indexing="ij")
    return np.sqrt(U**2 + V**2).astype(np.float32)


# ------------------------------------------------------------------------------
# CÔNG THỨC 2: BỘ LỌC THÔNG THẤP LÝ TƯỞNG (Ideal Low-Pass Filter - ILPF) - Slide 51
#
#               { 1   khi  D(u, v) <= D0   (cho tần số thấp đi qua)
#     H(u, v) = {
#               { 0   khi  D(u, v) > D0    (chặn tần số cao)
#
#   Tham số:
#       + D0 : Tần số cắt (Cut-off frequency) - bán kính hình tròn tại tâm.
#   Tác dụng:
#       + Giữ lại thành phần tần số thấp (màu nền, chuyển tiếp mượt mà).
#       + Loại bỏ tần số cao (nhiễu hạt, chi tiết sắc nét, đường biên).
#       + Kết quả ảnh: Bị LÀM MỜ (smoothing), làm mịn, khử nhiễu tần số cao.
# ------------------------------------------------------------------------------
def tao_bo_loc_thong_thap(D, D0=30):
    return (D <= D0).astype(np.float32)


# ------------------------------------------------------------------------------
# CÔNG THỨC 3: BỘ LỌC THÔNG CAO LÝ TƯỞNG (Ideal High-Pass Filter - IHPF) - Slide 52
#
#               { 0   khi  D(u, v) <= D0   (chặn tần số thấp)
#     H(u, v) = {                          = 1 - H_ILPF(u, v)
#               { 1   khi  D(u, v) > D0    (cho tần số cao đi qua)
#
#   Tham số:
#       + D0 : Tần số cắt.
#   Tác dụng:
#       + Triệt tiêu thành phần tần số thấp (mức xám nền, vùng đồng nhất).
#       + Giữ lại các thành phần tần số cao (nơi mức xám biến thiên nhanh).
#       + Kết quả ảnh: LÀM SẮC NÉT (sharpening), nổi rõ các cạnh, biên chi tiết.
# ------------------------------------------------------------------------------
def tao_bo_loc_thong_cao(D, D0=30):
    return (D > D0).astype(np.float32)


# ------------------------------------------------------------------------------
# CÔNG THỨC 4: BỘ LỌC THÔNG DẢI LÝ TƯỞNG (Ideal Band-Pass Filter - IBPF) - Slide 53
#
#               { 1   khi  D1 <= D(u, v) <= D2  (trong dải vành khăn)
#     H(u, v) = {
#               { 0   ngược lại
#
#   Tham số:
#       + D1 : Tần số cắt dưới (bán kính trong).
#       + D2 : Tần số cắt trên (bán kính ngoài), D1 < D2.
#   Tác dụng:
#       + Chỉ cho dải tần số trung gian [D1, D2] đi qua, chặn cả tần số quá thấp và quá cao.
#       + Kết quả ảnh: Trích xuất các hoa văn, kết cấu đặc trưng (texture) có chu kỳ xác định.
# ------------------------------------------------------------------------------
def tao_bo_loc_thong_dai(D, D1=20, D2=60):
    return ((D >= D1) & (D <= D2)).astype(np.float32)


# ------------------------------------------------------------------------------
# CÔNG THỨC 5: BỘ LỌC CHẮN DẢI LÝ TƯỞNG (Ideal Band-Stop Filter - IBSF) - Slide 54
#
#               { 0   khi  D1 <= D(u, v) <= D2  (chặn dải vành khăn)
#     H(u, v) = {                               = 1 - H_IBPF(u, v)
#               { 1   ngược lại
#
#   Tham số:
#       + D1, D2 : Dải tần số cần triệt tiêu (D1 < D2).
#   Tác dụng:
#       + Loại bỏ một dải tần số cụ thể, bảo toàn nền (tần số thấp) và chi tiết (tần số cao).
#       + Kết quả ảnh: Khử nhiễu tuần hoàn, nhiễu sọc lặp chu kỳ mà không làm hỏng cấu trúc ảnh.
# ------------------------------------------------------------------------------
def tao_bo_loc_chan_dai(D, D1=20, D2=60):
    return (~((D >= D1) & (D <= D2))).astype(np.float32)


# ==============================================================================
# PHẦN 2: CÁC CÔNG THỨC XỬ LÝ PHỔ VÀ CHUẨN HÓA KẾT QUẢ
# ==============================================================================

# ------------------------------------------------------------------------------
# CÔNG THỨC 6: PHỔ BIÊN ĐỘ VÀ NÉN DẢI ĐỘNG BẰNG HÀM LOG (LOG TRANSFORM)
#
#   1. Biên độ phổ Fourier:
#          |F(u, v)| = sqrt( Re(F(u,v))^2 + Im(F(u,v))^2 )
#
#   2. Biến đổi Logarit:
#          S(u, v) = log( 1 + |F(u, v)| )
#
#   Ý nghĩa:
#       + Thành phần một chiều DC (tại tâm) có năng lượng cực lớn so với các tần số cao.
#       + Nếu không dùng hàm log, ảnh phổ chỉ thấy 1 chấm sáng duy nhất ở giữa, xung quanh đen hoàn toàn.
#       + Hàm log giúp nén dải động, làm nổi rõ cấu trúc vân phổ để trực quan quan sát.
# ------------------------------------------------------------------------------
def tinh_pho_bien_do(F_complex):
    spectrum = np.log(1.0 + np.abs(F_complex))
    s_min, s_max = np.min(spectrum), np.max(spectrum)
    if s_max > s_min:
        return ((spectrum - s_min) / (s_max - s_min) * 255.0).astype(np.uint8)
    return np.zeros_like(spectrum, dtype=np.uint8)


# ------------------------------------------------------------------------------
# CÔNG THỨC 7: CHUẨN HÓA TUYẾN TÍNH MIN-MAX (MIN-MAX NORMALIZATION)
#
#                      Re(g(x, y)) - min(Re(g))
#       g_norm(x, y) = ------------------------ * 255
#                      max(Re(g))  - min(Re(g))
#
#   Ý nghĩa:
#       + Kết quả IFFT2 là ma trận số phức; ta lấy phần thực Re(g(x, y)).
#       + Sau khi lọc, giá trị điểm ảnh có thể bị âm hoặc vượt quá 255.
#       + Công thức ánh xạ toàn bộ khoảng [min, max] về đoạn chuẩn [0, 255] (uint8).
# ------------------------------------------------------------------------------
def chuan_hoa_anh_output(g_complex):
    g_val = np.real(g_complex)
    g_min, g_max = np.min(g_val), np.max(g_val)
    if g_max > g_min:
        return ((g_val - g_min) / (g_max - g_min) * 255.0).astype(np.uint8)
    return np.clip(g_val, 0, 255).astype(np.uint8)


# ==============================================================================
# PHẦN 3: THỰC THI 7 BƯỚC LỌC TRONG MIỀN TẦN SỐ
# ==============================================================================
#
#   CÔNG THỨC LỌC VÀ BIẾN ĐỔI NGƯỢC:
#       + Nhân phổ:        G(u, v) = F_shift(u, v) * H(u, v)
#       + Dịch ngược tâm:  G_unshift(u, v) = ifftshift(G(u, v))
#       + IFFT 2 chiều:    g(x, y) = IFFT2(G_unshift(u, v))
# ==============================================================================
def quy_trinh_loc_fourier(f, F_shift, H):
    # Bước 5: Nhân phổ đã dịch tâm với mặt nạ bộ lọc H(u, v)
    G_shift = F_shift * H
    pho_sau_loc = tinh_pho_bien_do(G_shift)
    
    # Bước 6: Biến đổi Fourier ngược 2D
    G_unshift = np.fft.ifftshift(G_shift)   # Dịch tâm về vị trí ban đầu
    g_complex = np.fft.ifft2(G_unshift)     # Biến đổi ngược IFFT2
    
    # Bước 7: Chuẩn hóa kết quả về miền [0, 255]
    g_output = chuan_hoa_anh_output(g_complex)
    
    return {
        "H": H,
        "G_shift": G_shift,
        "pho_sau_loc": pho_sau_loc,
        "g_output": g_output
    }


# ==============================================================================
# PHẦN 4: HÀM CHÍNH - ĐIỀU PHỐI VÀ VẼ ĐỒ HỌA TRỰC QUAN
# ==============================================================================
def main():
    print("=" * 75)
    print("BÀI TẬP 3: XỬ LÝ ẢNH TRONG MIỀN TẦN SỐ VỚI BIẾN ĐỔI FOURIER 2D")
    print("=" * 75)
    
    # --------------------------------------------------------------------------
    # BƯỚC 1: ĐỌC ẢNH VÀ CHUYỂN SANG ẢNH XÁM f(x, y)
    #
    #   CÔNG THỨC CHUYỂN ẢNH XÁM (ITU-R BT.601):
    #       f(x, y) = 0.299 * R(x, y) + 0.587 * G(x, y) + 0.114 * B(x, y)
    # --------------------------------------------------------------------------
    ten_anh = "anh_nhieu.jpg" if os.path.exists("anh_nhieu.jpg") else "bien_xanh.jpg"
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        ten_anh = sys.argv[1]

    print(f"\n[Bước 1] Đọc ảnh đầu vào: {ten_anh}")
    f_color = cv2.imread(ten_anh)
    if f_color is None:
        print(f"Lỗi: Không tìm thấy ảnh '{ten_anh}'!")
        return

    # Áp dụng công thức chuyển ảnh xám
    B = f_color[:, :, 0].astype(np.float32)
    G = f_color[:, :, 1].astype(np.float32)
    R = f_color[:, :, 2].astype(np.float32)
    f = (0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)

    # Giới hạn kích thước tối đa 512px để xử lý nhanh và hiển thị rõ
    max_dim = 512
    h, w = f.shape
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        f = cv2.resize(f, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    M, N = f.shape
    print(f"-> Kích thước ảnh f(x, y): M={M}, N={N}")
    print(f"-> Tâm phổ tần số (u0, v0) = ({M/2:.1f}, {N/2:.1f})")

    # --------------------------------------------------------------------------
    # BƯỚC 2 & 3: BIẾN ĐỔI FOURIER 2D VÀ DỊCH TÂM PHỔ
    # --------------------------------------------------------------------------
    print("\n[Bước 2 & 3] Biến đổi Fourier 2D và dịch tâm phổ F_shift(u, v)...")
    F = np.fft.fft2(f.astype(np.float32))    # Bước 2: FFT 2D
    F_shift = np.fft.fftshift(F)            # Bước 3: Dịch tâm phổ về giữa
    pho_goc = tinh_pho_bien_do(F_shift)      # Phổ biên độ log(1 + |F|)

    # --------------------------------------------------------------------------
    # BƯỚC 4: THIẾT KẾ 4 BỘ LỌC TẦN SỐ H(u, v)
    # --------------------------------------------------------------------------
    D0_val = 30   # Tần số cắt cho Low-pass và High-pass
    D1_val = 20   # Tần số cắt dưới cho Band-pass và Band-stop
    D2_val = 60   # Tần số cắt trên cho Band-pass và Band-stop

    print(f"\n[Bước 4] Thiết kế 4 bộ lọc H(u, v): D0={D0_val}, D1={D1_val}, D2={D2_val}")
    D = tinh_ma_tran_khoang_cach(M, N)  # Tính ma trận khoảng cách D(u, v) một lần

    danh_sach_loc = [
        {
            "id": "lp",
            "ten": "Low-pass (Thông thấp)",
            "cong_thuc": f"H=1 khi D <= {D0_val}",
            "mau": "darkgreen",
            "H": tao_bo_loc_thong_thap(D, D0=D0_val)
        },
        {
            "id": "hp",
            "ten": "High-pass (Thông cao)",
            "cong_thuc": f"H=1 khi D > {D0_val}",
            "mau": "darkred",
            "H": tao_bo_loc_thong_cao(D, D0=D0_val)
        },
        {
            "id": "bp",
            "ten": "Band-pass (Thông dải)",
            "cong_thuc": f"H=1 khi {D1_val} <= D <= {D2_val}",
            "mau": "darkorange",
            "H": tao_bo_loc_thong_dai(D, D1=D1_val, D2=D2_val)
        },
        {
            "id": "bs",
            "ten": "Band-stop (Chắn dải)",
            "cong_thuc": f"H=0 khi {D1_val} <= D <= {D2_val}",
            "mau": "purple",
            "H": tao_bo_loc_chan_dai(D, D1=D1_val, D2=D2_val)
        }
    ]

    # --------------------------------------------------------------------------
    # BƯỚC 5, 6, 7: NHÂN BỘ LỌC -> IFFT2 -> CHUẨN HÓA
    # --------------------------------------------------------------------------
    print("\n[Bước 5, 6, 7] Đang thực hiện lọc tần số, biến đổi ngược và chuẩn hoá...")
    for item in danh_sach_loc:
        item["kq"] = quy_trinh_loc_fourier(f, F_shift, item["H"])

    # ==========================================================================
    # HÌNH 1: TỔNG QUAN QUY TRÌNH MIỀN TẦN SỐ (ẢNH GỐC, PHỔ GỐC, MẶT NẠ, PHỔ SAU LỌC)
    # ==========================================================================
    print("\n[Đồ họa 1] Đang vẽ Figure 1: Tổng quan miền tần số...")
    fig1 = plt.figure(figsize=(15, 10), facecolor="white")
    plt.suptitle("Bài 3 - Tổng quan lọc ảnh trong miền tần số (Frequency Domain Filtering)\n"
                 "Bước 1 (Ảnh gốc) -> Bước 2, 3 (Phổ |F|) -> Bước 4 (Bộ lọc H) -> Bước 5 (Phổ |G|)",
                 fontsize=13, fontweight="bold", y=0.98)

    gs1 = fig1.add_gridspec(3, 4, height_ratios=[1.1, 1.0, 1.0], hspace=0.35, wspace=0.25)

    # Hàng 1: Ảnh gốc & Phổ gốc |F(u, v)|
    ax_goc = fig1.add_subplot(gs1[0, 0:2])
    ax_goc.imshow(f, cmap="gray")
    ax_goc.set_title("Bước 1: Ảnh gốc f(x, y)", fontsize=11, fontweight="bold")
    ax_goc.axis("off")

    ax_pho = fig1.add_subplot(gs1[0, 2:4])
    ax_pho.imshow(pho_goc, cmap="magma")
    ax_pho.set_title("Bước 2-3: Phổ biên độ |F(u, v)| = log(1 + |F|)", fontsize=11, fontweight="bold")
    ax_pho.axis("off")

    # Hàng 2: Mặt nạ 4 bộ lọc H(u, v)
    for col_idx, item in enumerate(danh_sach_loc):
        ax_h = fig1.add_subplot(gs1[1, col_idx])
        ax_h.imshow(item["H"], cmap="gray", vmin=0, vmax=1)
        ax_h.set_title(f"Bước 4: {item['ten']}\n{item['cong_thuc']}", fontsize=10, fontweight="bold")
        ax_h.axis("off")

    # Hàng 3: Phổ sau lọc |G(u, v)|
    for col_idx, item in enumerate(danh_sach_loc):
        ax_g = fig1.add_subplot(gs1[2, col_idx])
        ax_g.imshow(item["kq"]["pho_sau_loc"], cmap="magma")
        ax_g.set_title(f"Bước 5: |G(u, v)|\n{item['ten']}", fontsize=10, fontweight="bold")
        ax_g.axis("off")

    fig1.subplots_adjust(top=0.90, bottom=0.04, left=0.06, right=0.94)
    file_fig1 = "ket_qua_bai3_tong_quan.png"
    fig1.savefig(file_fig1, dpi=200, bbox_inches="tight")
    print(f"-> Đã lưu Figure 1: {file_fig1}")

    # ==========================================================================
    # HÌNH 2: KẾT QUẢ 4 ẢNH MỚI g(x, y) SAU LỌC (BƯỚC 6 & BƯỚC 7)
    # Bố cục 2 hàng x 3 cột: Ảnh gốc + 4 ảnh sau lọc
    # ==========================================================================
    print("\n[Đồ họa 2] Đang vẽ Figure 2: Kết quả các ảnh sau lọc (Bước 6 & 7)...")
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 9.5), facecolor="white")
    plt.suptitle("Bước 6 & 7 - Biến đổi Fourier ngược IFFT2 -> Thu được 4 ảnh mới g(x, y) đã chuẩn hóa",
                 fontsize=13, fontweight="bold", y=0.97)

    # (0, 0): Ảnh gốc f(x, y)
    axes2[0, 0].imshow(f, cmap="gray")
    axes2[0, 0].set_title("Ảnh gốc f(x, y)\n(đối chứng so sánh)", fontsize=11, fontweight="bold", color="navy")
    axes2[0, 0].axis("off")

    # Bản đồ vị trí vẽ cho 4 bộ lọc trên lưới 2x3
    vi_tri = [(0, 1), (0, 2), (1, 0), (1, 1)]
    for idx, (r, c) in enumerate(vi_tri):
        item = danh_sach_loc[idx]
        ax = axes2[r, c]
        ax.imshow(item["kq"]["g_output"], cmap="gray")
        ax.set_title(f"Bước 6-7: {item['ten']}\n{item['cong_thuc']}",
                     fontsize=10.5, fontweight="bold", color=item["mau"])
        ax.axis("off")

    # Ô (1, 2) trống: tắt hiển thị để giao diện gọn gàng
    axes2[1, 2].axis("off")

    fig2.tight_layout()
    fig2.subplots_adjust(top=0.89, hspace=0.25, wspace=0.15)
    file_fig2 = "ket_qua_bai3_anh_sau_loc.png"
    fig2.savefig(file_fig2, dpi=200, bbox_inches="tight")
    print(f"-> Đã lưu Figure 2: {file_fig2}")

    # Lưu 4 ảnh kết quả chi tiết ra thư mục
    os.makedirs("ket_qua_bai3_chi_tiet", exist_ok=True)
    for item in danh_sach_loc:
        duong_dan = os.path.join("ket_qua_bai3_chi_tiet", f"{item['id']}_g_output.png")
        cv2.imwrite(duong_dan, item["kq"]["g_output"])
        print(f"   + Lưu ảnh {item['id']}: {duong_dan}")

    print("\nHiển thị các cửa sổ kết quả...")
    plt.show()
    print("=" * 75)
    print("HOÀN THÀNH XỬ LÝ VÀ HIỂN THỊ BÀI TẬP 3!")
    print("=" * 75)


if __name__ == "__main__":
    main()
