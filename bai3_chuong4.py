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
# HÀM BỔ TRỢ: THU PHÓNG KÍCH THƯỚC VỀ 512x512 HOẶC 256x256 BẰNG VÒNG LẶP FOR
def thu_phong_anh(anh, chieu_moi=512):
    """
    Thu phóng ảnh về kích thước vuông (chieu_moi x chieu_moi)
    """
    h_cu, w_cu = anh.shape[:2]
    hang_idx = np.linspace(0, h_cu - 1, chieu_moi).astype(int)
    cot_idx = np.linspace(0, w_cu - 1, chieu_moi).astype(int)

    if anh.ndim == 2:
        anh_moi = np.zeros((chieu_moi, chieu_moi), dtype=anh.dtype)
        for i in range(chieu_moi):
            for j in range(chieu_moi):
                anh_moi[i, j] = anh[hang_idx[i], cot_idx[j]]
    else:
        so_kenh = anh.shape[2]
        anh_moi = np.zeros((chieu_moi, chieu_moi, so_kenh), dtype=anh.dtype)
        for i in range(chieu_moi):
            for j in range(chieu_moi):
                for c in range(so_kenh):
                    anh_moi[i, j, c] = anh[hang_idx[i], cot_idx[j], c]
    return anh_moi
# CÔNG THỨC 1: TÍNH BIỂU ĐỒ HISTOGRAM BẰNG VÒNG LẶP FOR (SLIDE 9, 12, 18)
#   Biểu thức toán học:
#       h(r_k) = Tổng số pixel trong ảnh có mức cường độ r_k
#       với r_k in [0, 255] (256 mức xám đối với ảnh 8-bit).
#   Cách tính:
#       Duyệt qua từng hàng i từ 0 đến rows-1:
#           Duyệt qua từng cột j từ 0 đến cols-1:
#               pixel_val = anh[i, j]
#               h[pixel_val] += 1
def tinh_histogram_1_kenh(ma_tran_2d):
    """
    Tính histogram cho 1 kênh ảnh 2D bằng vòng lặp FOR.
    """
    rows, cols = ma_tran_2d.shape
    hist = np.zeros(256, dtype=int)
    for i in range(rows):
        for j in range(cols):
            pixel_val = int(ma_tran_2d[i, j])
            hist[pixel_val] += 1
    return hist

def tinh_histogram_anh_mau(anh_bgr):
    """
    Tính histogram cho 3 kênh màu Blue, Green, Red riêng biệt bằng vòng lặp FOR.
    """
    rows, cols, _ = anh_bgr.shape
    hist_B = np.zeros(256, dtype=int)
    hist_G = np.zeros(256, dtype=int)
    hist_R = np.zeros(256, dtype=int)

    for i in range(rows):
        for j in range(cols):
            hist_B[int(anh_bgr[i, j, 0])] += 1  # Kênh Blue
            hist_G[int(anh_bgr[i, j, 1])] += 1  # Kênh Green
            hist_R[int(anh_bgr[i, j, 2])] += 1  # Kênh Red

    return hist_B, hist_G, hist_R

# CÔNG THỨC 2: CHUYỂN ẢNH MÀU SANG ẢNH XÁM BẰNG TRUNG BÌNH CỘNG (YÊU CẦU 3)
#   Biểu thức toán học theo yêu cầu đề bài:
#       Gray(x, y) = round( ( R(x, y) + G(x, y) + B(x, y) ) / 3 )
#   Lưu ý:
#       Phải ép kiểu int trước khi cộng để tránh tràn số 8-bit (uint8 overflow khi tổng > 255).
#       Xử lý hoàn toàn bằng vòng lặp FOR.
def chuyen_mau_sang_xam_trung_binh(anh_bgr):
    """
    Chuyển ảnh màu RGB (BGR trong OpenCV) sang ảnh xám bằng cách
    lấy trung bình cộng của 3 kênh màu sử dụng vòng lặp FOR.
    """
    rows, cols, _ = anh_bgr.shape
    anh_xam = np.zeros((rows, cols), dtype=np.uint8)

    for i in range(rows):
        for j in range(cols):
            b = int(anh_bgr[i, j, 0])
            g = int(anh_bgr[i, j, 1])
            r = int(anh_bgr[i, j, 2])
            # Trung bình cộng 3 kênh màu
            tb = int(round((r + g + b) / 3.0))
            # Cắt giá trị trong khoảng [0, 255]
            anh_xam[i, j] = min(max(tb, 0), 255)

    return anh_xam

# CÔNG THỨC 3: THUẬT TOÁN CÂN BẰNG HISTOGRAM 5 BƯỚC (SLIDE 16, 17, 18)
#   Bước 1: Tính histogram h(r_k) bằng vòng lặp FOR (số pixel có giá trị r_k).
#   Bước 2: Tính xác suất xuất hiện p(r_k) = h(r_k) / (M * N)
#           với M, N là số hàng và số cột của ảnh.
#   Bước 3: Tính hàm phân phối tích lũy CDF:
#           c(r_k) = Tổng từ j=0 đến k của p(r_j)
#   Bước 4: Tính mức xám mới s_k và làm tròn:
#           s_k = round( (L - 1) * c(r_k) )   với L = 256 mức xám (L - 1 = 255)
#   Bước 5: Ánh xạ gán lại giá trị cho từng pixel bằng vòng lặp FOR:
#           img_eq[i, j] = s_k[ img_gray[i, j] ]

def can_bang_histogram_1_kenh(img_gray):
    """
    Thực hiện cân bằng Histogram cho ma trận ảnh xám 1 kênh
    theo thuật toán 5 bước chuẩn của Slide 16-18 bằng vòng lặp FOR.
    """
    rows, cols = img_gray.shape
    tong_so_pixel = rows * cols

    # --- Bước 1: Tính histogram h(r_k) bằng vòng lặp FOR ---
    h_rk = np.zeros(256, dtype=int)
    for i in range(rows):
        for j in range(cols):
            h_rk[int(img_gray[i, j])] += 1

    # --- Bước 2: Tính xác suất xuất hiện p(r_k) ---
    p_rk = h_rk / float(tong_so_pixel)

    # --- Bước 3: Tính hàm phân phối tích lũy c(r_k) (CDF) bằng vòng lặp FOR ---
    c_rk = np.zeros(256, dtype=np.float64)
    tong_tich_luy = 0.0
    for k in range(256):
        tong_tich_luy += p_rk[k]
        c_rk[k] = tong_tich_luy

    # --- Bước 4: Ánh xạ theo công thức s_k = round((L - 1) * c_rk) với L = 256 ---
    L = 256
    s_k = np.zeros(256, dtype=np.uint8)
    for k in range(256):
        s_k[k] = int(round((L - 1) * c_rk[k]))

    # --- Bước 5: Tạo ảnh mới và gán lại giá trị pixel bằng vòng lặp FOR ---
    img_eq = np.zeros((rows, cols), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            img_eq[i, j] = s_k[img_gray[i, j]]

    # Tính luôn histogram của ảnh sau cân bằng bằng vòng lặp FOR
    hist_eq = np.zeros(256, dtype=int)
    for i in range(rows):
        for j in range(cols):
            hist_eq[int(img_eq[i, j])] += 1

    return img_eq, h_rk, hist_eq, c_rk, s_k

# CÔNG THỨC 4: CÂN BẰNG HISTOGRAM CHO ẢNH MÀU (SLIDE 19)
#   Phương pháp 1: Cân bằng trong không gian RGB
#       - Cân bằng Histogram độc lập trên từng kênh màu Red, Green, Blue.
#       - Ghép 3 kênh lại thành ảnh màu.
#       - Nhược điểm: Có thể làm ngả màu / thay đổi sắc độ tự nhiên.
#   Phương pháp 2: Cân bằng trong không gian YCrCb
#       - Chuyển RGB -> YCrCb theo chuẩn ITU-R BT.601:
#           Y  =  0.299*R + 0.587*G + 0.114*B          (Độ sáng Luminance)
#           Cr = (R - Y)*0.713 + 128 = 0.500*R - 0.419*G - 0.081*B + 128
#           Cb = (B - Y)*0.564 + 128 = -0.169*R - 0.331*G + 0.500*B + 128
#       - Chỉ cân bằng Histogram trên kênh Y (độ sáng), giữ nguyên Cr, Cb (màu sắc).
#       - Chuyển ngược lại RGB:
#           R = Y + 1.402*(Cr - 128)
#           G = Y - 0.344136*(Cb - 128) - 0.714136*(Cr - 128)
#           B = Y + 1.772*(Cb - 128)
#       - Ưu điểm: Tăng độ tương phản nhưng BẢO TOÀN NGUYÊN VẸN MÀU SẮC TỰ NHIÊN!

def can_bang_histogram_mau_rgb(anh_bgr):
    """
    Cân bằng Histogram ảnh màu trong không gian RGB (BGR)
    bằng cách cân bằng riêng từng kênh B, G, R bằng vòng lặp FOR.
    """
    rows, cols, _ = anh_bgr.shape
    anh_eq_rgb = np.zeros((rows, cols, 3), dtype=np.uint8)

    # Tách và cân bằng từng kênh riêng biệt
    for c in range(3):
        kenh_goc = anh_bgr[:, :, c]
        kenh_eq, _, _, _, _ = can_bang_histogram_1_kenh(kenh_goc)
        for i in range(rows):
            for j in range(cols):
                anh_eq_rgb[i, j, c] = kenh_eq[i, j]

    return anh_eq_rgb

def chuyen_bgr_sang_ycrcb_thu_cong(anh_bgr):
    """Chuyển đổi BGR sang YCrCb bằng vòng lặp FOR."""
    rows, cols, _ = anh_bgr.shape
    Y = np.zeros((rows, cols), dtype=np.float32)
    Cr = np.zeros((rows, cols), dtype=np.float32)
    Cb = np.zeros((rows, cols), dtype=np.float32)

    for i in range(rows):
        for j in range(cols):
            b = float(anh_bgr[i, j, 0])
            g = float(anh_bgr[i, j, 1])
            r = float(anh_bgr[i, j, 2])
            y_val = 0.299 * r + 0.587 * g + 0.114 * b
            Y[i, j] = y_val
            Cr[i, j] = 0.500 * r - 0.4187 * g - 0.0813 * b + 128.0
            Cb[i, j] = -0.1687 * r - 0.3313 * g + 0.500 * b + 128.0

    return Y, Cr, Cb

def chuyen_ycrcb_sang_bgr_thu_cong(Y, Cr, Cb):
    """Chuyển đổi ngược YCrCb sang BGR bằng vòng lặp FOR."""
    rows, cols = Y.shape
    anh_bgr = np.zeros((rows, cols, 3), dtype=np.uint8)

    for i in range(rows):
        for j in range(cols):
            y_val = Y[i, j]
            cr_val = Cr[i, j] - 128.0
            cb_val = Cb[i, j] - 128.0

            r = y_val + 1.402 * cr_val
            g = y_val - 0.344136 * cb_val - 0.714136 * cr_val
            b = y_val + 1.772 * cb_val

            anh_bgr[i, j, 0] = int(min(max(round(b), 0), 255))
            anh_bgr[i, j, 1] = int(min(max(round(g), 0), 255))
            anh_bgr[i, j, 2] = int(min(max(round(r), 0), 255))

    return anh_bgr

def can_bang_histogram_mau_ycrcb(anh_bgr):
    """
    Cân bằng Histogram ảnh màu trong không gian YCrCb:
    Chỉ cân bằng trên kênh độ sáng Y bằng vòng lặp FOR, giữ nguyên sắc độ Cr, Cb.
    """
    rows, cols, _ = anh_bgr.shape
    # Bước 1: Đổi sang Y, Cr, Cb
    Y, Cr, Cb = chuyen_bgr_sang_ycrcb_thu_cong(anh_bgr)

    # Bước 2: Cân bằng Histogram cho kênh Y (chuẩn hóa về uint8 để cân bằng)
    Y_uint8 = np.clip(np.round(Y), 0, 255).astype(np.uint8)
    Y_eq, _, _, _, _ = can_bang_histogram_1_kenh(Y_uint8)

    # Bước 3: Ghép lại và đổi ngược sang BGR
    anh_eq_ycrcb = chuyen_ycrcb_sang_bgr_thu_cong(Y_eq.astype(np.float32), Cr, Cb)
    return anh_eq_ycrcb

# ==============================================================================
# HÀM TỔNG HỢP VÀ ĐƯA RA NHẬN XÉT GỌN GÀNG TỪ YÊU CẦU 1 ĐẾN YÊU CẦU 6
# ==============================================================================
def dua_ra_nhan_xet_tong_hop(hist_B, hist_G, hist_R, hist_gray, tong_pixel, anh_xam_eq):
    """
    Gom và tổng hợp nhận xét ngắn gọn, súc tích từ Yêu cầu 1 đến 6
    dựa trên lý thuyết Slide 7, 14, 16, 19, 20.
    """
    muc_xam = np.arange(256)
    mean_B = float(np.sum(muc_xam * hist_B) / tong_pixel)
    mean_G = float(np.sum(muc_xam * hist_G) / tong_pixel)
    mean_R = float(np.sum(muc_xam * hist_R) / tong_pixel)
    mean_gray = float(np.sum(muc_xam * hist_gray) / tong_pixel)
    std_gray = float(np.sqrt(np.sum(((muc_xam - mean_gray) ** 2) * hist_gray) / tong_pixel))
    pixel_sang = float(np.sum(hist_gray[128:]) / tong_pixel * 100.0)
    mean_gray_eq = float(np.mean(anh_xam_eq))

    nhan_xet = [
        "===============================================================================",
        "       TỔNG HỢP NHẬN XÉT ĐÁNH GIÁ TỪ YÊU CẦU 1 ĐẾN YÊU CẦU 6 (BÀI 3)",
        "===============================================================================",
        f"1. Yêu cầu 1 (Histogram 3 kênh màu):",
        f"   - Kênh Blue (TB: {mean_B:.1f}) và Green (TB: {mean_G:.1f}) dồn mạnh về dải sáng cao (180 - 240).",
        f"   - Kênh Red (TB: {mean_R:.1f}) thấp hơn rõ rệt, chỉ tập trung ở dải trung bình - thấp.",
        "",
        f"2. Yêu cầu 2 (Nhận xét tổng thể ảnh bien_xanh.jpg):",
        f"   - Màu sắc: Gam màu xanh lam & lục chiếm ưu thế tuyệt đối (đặc trưng cảnh biển và bầu trời).",
        f"   - Độ sáng: Thuộc dạng 'Ảnh sáng' (Light image), có {pixel_sang:.1f}% điểm ảnh ở nửa sáng (>= 128).",
        f"   - Tương phản: Độ lệch chuẩn {std_gray:.1f}, phân bố trải rộng nhưng bị lệch về bên phải.",
        "",
        f"3. Yêu cầu 3 (Ảnh xám trung bình cộng 3 kênh):",
        f"   - Công thức Gray = (R + G + B) / 3 cho ảnh xám hài hòa, mức xám TB đạt {mean_gray:.1f},",
        f"     bảo toàn cấu trúc phân bố ánh sáng tự nhiên của cảnh quan.",
        "",
        f"4. Yêu cầu 4 (Histogram ảnh xám):",
        f"   - Biểu đồ dồn về phía bên phải, khớp với đặc trưng của ảnh sáng tự nhiên ngoài trời.",
        "",
        f"5. Yêu cầu 5 (Cân bằng Histogram ảnh xám):",
        f"   - Mức xám được kéo giãn trải đều dải [0, 255] (độ sáng TB dịch về mức trung tính {mean_gray_eq:.1f}).",
        f"   - Tương phản tăng mạnh: Vách đá/bóng râm sâu hơn, sóng biển và mây nổi bật rõ chi tiết.",
        "",
        f"6. Yêu cầu 6 (Cân bằng ảnh màu: So sánh không gian RGB và YCrCb):",
        f"   - Không gian RGB: Cân bằng riêng từng kênh làm đổi tỉ lệ màu, khiến ảnh bị ngả màu / đổi sắc.",
        f"   - Không gian YCrCb: Chỉ cân bằng kênh độ sáng Y, giữ nguyên 2 kênh sắc độ Cr, Cb.",
        f"     -> Kết quả: Tăng tương phản vượt trội mà BẢO TOÀN TRỌN VẸN MÀU XANH TỰ NHIÊN CỦA BIỂN.",
        "==============================================================================="
    ]

    stats = {
        "mean_B": mean_B, "mean_G": mean_G, "mean_R": mean_R,
        "mean_gray": mean_gray, "std_gray": std_gray,
        "mean_gray_eq": mean_gray_eq, "pixel_sang": pixel_sang
    }
    return "\n".join(nhan_xet), stats

# HÀM CHÍNH THỰC THI BÀI TẬP 3 CHƯƠNG 4
def main():
    print("=" * 80)
    print("BÀI TẬP THỰC HÀNH 3 - CHƯƠNG 4: BIỂU ĐỒ TẦN SUẤT (HISTOGRAM)")
    print("=" * 80)

    # BƯỚC 0: ĐỌC ẢNH VÀ CHUẨN BỊ KÍCH THƯỚC (512x512)
    duong_dan_anh = "bien_xanh.jpg"
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        duong_dan_anh = sys.argv[1]

    print(f"\n[Bước 0] Đang đọc ảnh: '{duong_dan_anh}'...")
    anh_goc = cv2.imread(duong_dan_anh)
    if anh_goc is None:
        print(f"Lỗi: Không tìm thấy ảnh '{duong_dan_anh}'!")
        return

    h_goc, w_goc = anh_goc.shape[:2]
    print(f"-> Kích thước ảnh gốc: {w_goc}x{h_goc}")

    # Thu phóng ảnh về 512x512 theo đúng đề bài (256x256, 512x512)
    KICH_THUOC_CHUAN = 512
    anh_mau = thu_phong_anh(anh_goc, chieu_moi=KICH_THUOC_CHUAN)
    M, N = anh_mau.shape[:2]
    tong_pixel = M * N
    print(f"-> Đã thu phóng ảnh về kích thước chuẩn đề bài: {M}x{N} ({tong_pixel} pixels)")

    # YÊU CẦU 1: TÍNH HISTOGRAM TỪNG KÊNH MÀU
    print("\n[Yêu cầu 1] Đang tính biểu đồ Histogram cho 3 kênh màu (Blue, Green, Red) bằng vòng lặp FOR...")
    hist_B, hist_G, hist_R = tinh_histogram_anh_mau(anh_mau)

    # YÊU CẦU 3 & 4: CHUYỂN SANG ẢNH XÁM BẰNG TRUNG BÌNH CỘNG & TÍNH HISTOGRAM ẢNH XÁM
    print("\n[Yêu cầu 3] Chuyển đổi ảnh màu sang ảnh xám bằng TRUNG BÌNH CỘNG 3 kênh màu...")
    anh_xam = chuyen_mau_sang_xam_trung_binh(anh_mau)

    print("\n[Yêu cầu 4] Tính biểu đồ Histogram của ảnh xám bằng vòng lặp FOR...")
    hist_gray = tinh_histogram_1_kenh(anh_xam)

    # YÊU CẦU 5: CÂN BẰNG HISTOGRAM CHO ẢNH XÁM
    print("\n[Yêu cầu 5] Thực hiện thuật toán Cân bằng Histogram 5 bước cho ảnh xám...")
    anh_xam_eq, _, hist_xam_eq, cdf_xam, sk_xam = can_bang_histogram_1_kenh(anh_xam)

    # YÊU CẦU 6: CÂN BẰNG HISTOGRAM CHO ẢNH MÀU (KHÔNG GIAN RGB & YCrCb)
    print("\n[Yêu cầu 6] Thực hiện cân bằng Histogram cho ảnh màu (RGB & YCrCb)...")
    anh_mau_eq_rgb = can_bang_histogram_mau_rgb(anh_mau)
    anh_mau_eq_ycrcb = can_bang_histogram_mau_ycrcb(anh_mau)

    # GOM VÀ IN BẢNG NHẬN XÉT GỌN GÀNG TỪ YÊU CẦU 1 ĐẾN 6
    print("\n")
    van_ban_nhan_xet, stats = dua_ra_nhan_xet_tong_hop(hist_B, hist_G, hist_R, hist_gray, tong_pixel, anh_xam_eq)
    print(van_ban_nhan_xet)

    # PHẦN ĐỒ HỌA: HIỂN THỊ TRỰC QUAN CÁC KẾT QUẢ THEO TỪNG YÊU CẦU
    muc_xam = np.arange(256)

    # CỬA SỔ 1 (FIGURE 1): YÊU CẦU 1, 2, 3, 4
    # (Ảnh màu, Histogram 3 kênh, Nhận xét, Ảnh xám, Histogram ảnh xám)
    print("\n[Đồ họa 1] Vẽ Figure 1: Biểu đồ Histogram các kênh màu và ảnh xám...")
    fig1 = plt.figure(figsize=(15, 10), facecolor="white")
    plt.suptitle("BÀI TẬP 3 (CHƯƠNG 4) - YÊU CẦU 1, 2, 3, 4: HISTOGRAM ẢNH MÀU VÀ ẢNH XÁM",
                 fontsize=13, fontweight="bold", y=0.98)

    gs1 = fig1.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    # (0, 0): Ảnh màu gốc f(x, y)
    ax_mau = fig1.add_subplot(gs1[0, 0])
    ax_mau.imshow(cv2.cvtColor(anh_mau, cv2.COLOR_BGR2RGB))
    ax_mau.set_title(f"Ảnh màu tự nhiên '{duong_dan_anh}' ({M}x{N})", fontsize=11, fontweight="bold")
    ax_mau.axis("off")

    # (0, 1): Yêu cầu 1 - Histogram 3 kênh màu vẽ trên cùng 1 biểu đồ
    ax_hist_mau = fig1.add_subplot(gs1[0, 1])
    ax_hist_mau.plot(muc_xam, hist_R, color="red", label=f"Kênh Red (TB: {stats['mean_R']:.1f})", linewidth=1.8)
    ax_hist_mau.plot(muc_xam, hist_G, color="green", label=f"Kênh Green (TB: {stats['mean_G']:.1f})", linewidth=1.8)
    ax_hist_mau.plot(muc_xam, hist_B, color="blue", label=f"Kênh Blue (TB: {stats['mean_B']:.1f})", linewidth=1.8)
    ax_hist_mau.set_title("Yêu cầu 1: Histogram 3 kênh màu trên CÙNG MỘT BIỂU ĐỒ", fontsize=11, fontweight="bold")
    ax_hist_mau.set_xlabel("Giá trị mức xám (0 - 255)", fontsize=10)
    ax_hist_mau.set_ylabel("Số lượng điểm ảnh (Pixels)", fontsize=10)
    ax_hist_mau.set_xlim([0, 256])
    ax_hist_mau.grid(True, linestyle="--", alpha=0.5)
    ax_hist_mau.legend(loc="upper left", fontsize=9)

    # (1, 0): Yêu cầu 3 - Ảnh xám chuyển đổi bằng trung bình cộng 3 kênh
    ax_xam = fig1.add_subplot(gs1[1, 0])
    ax_xam.imshow(anh_xam, cmap="gray")
    ax_xam.set_title("Yêu cầu 3: Ảnh xám = (R + G + B) / 3", fontsize=11, fontweight="bold")
    ax_xam.axis("off")

    # (1, 1): Yêu cầu 4 - Biểu đồ Histogram của ảnh xám
    ax_hist_xam = fig1.add_subplot(gs1[1, 1])
    ax_hist_xam.bar(muc_xam, hist_gray, color="gray", width=1.0, edgecolor="black", linewidth=0.3)
    ax_hist_xam.set_title(f"Yêu cầu 4: Histogram ảnh xám (Độ sáng TB: {stats['mean_gray']:.1f})", fontsize=11, fontweight="bold")
    ax_hist_xam.set_xlabel("Giá trị mức xám (0 - 255)", fontsize=10)
    ax_hist_xam.set_ylabel("Số lượng điểm ảnh (Pixels)", fontsize=10)
    ax_hist_xam.set_xlim([0, 256])
    ax_hist_xam.grid(True, linestyle="--", alpha=0.5)

    fig1.savefig("ket_qua_bai3_chuong4_cau1_4.png", dpi=200, bbox_inches="tight")
    print("-> Đã lưu Figure 1 vào file: 'ket_qua_bai3_chuong4_cau1_4.png'")

    # CỬA SỔ 2 (FIGURE 2): YÊU CẦU 5 - CÂN BẰNG HISTOGRAM ẢNH XÁM
    # (Ảnh gốc xám, Histogram xám gốc, Ảnh xám sau cân bằng, Histogram sau cân bằng)
    print("\n[Đồ họa 2] Vẽ Figure 2: Kết quả cân bằng Histogram ảnh xám (Yêu cầu 5)...")
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 9), facecolor="white")
    plt.suptitle("BÀI TẬP 3 (CHƯƠNG 4) - YÊU CẦU 5: CÂN BẰNG HISTOGRAM CHO ẢNH XÁM",
                 fontsize=13, fontweight="bold", y=0.98)

    # Ảnh xám trước cân bằng
    axes2[0, 0].imshow(anh_xam, cmap="gray")
    axes2[0, 0].set_title("Ảnh xám ban đầu (Trước cân bằng)", fontsize=11, fontweight="bold")
    axes2[0, 0].axis("off")

    # Histogram ảnh xám trước cân bằng
    axes2[0, 1].bar(muc_xam, hist_gray, color="dimgray", width=1.0)
    axes2[0, 1].set_title(f"Histogram trước cân bằng (Độ sáng TB: {stats['mean_gray']:.1f})", fontsize=11, fontweight="bold")
    axes2[0, 1].set_xlim([0, 256])
    axes2[0, 1].set_xlabel("Mức xám r_k (0 - 255)")
    axes2[0, 1].set_ylabel("Số lượng pixel h(r_k)")
    axes2[0, 1].grid(True, linestyle="--", alpha=0.5)

    # Ảnh xám sau cân bằng
    axes2[1, 0].imshow(anh_xam_eq, cmap="gray")
    axes2[1, 0].set_title("Ảnh xám SAU KHI CÂN BẰNG HISTOGRAM", fontsize=11, fontweight="bold", color="darkgreen")
    axes2[1, 0].axis("off")

    # Histogram ảnh xám sau cân bằng
    axes2[1, 1].bar(muc_xam, hist_xam_eq, color="darkgreen", width=1.0)
    axes2[1, 1].set_title(f"Histogram sau cân bằng (Trải đều dải [0, 255])", fontsize=11, fontweight="bold", color="darkgreen")
    axes2[1, 1].set_xlim([0, 256])
    axes2[1, 1].set_xlabel("Mức xám s_k (0 - 255)")
    axes2[1, 1].set_ylabel("Số lượng pixel h(s_k)")
    axes2[1, 1].grid(True, linestyle="--", alpha=0.5)

    fig2.tight_layout()
    fig2.subplots_adjust(top=0.90, hspace=0.25, wspace=0.20)
    fig2.savefig("ket_qua_bai3_chuong4_cau5.png", dpi=200, bbox_inches="tight")
    print("-> Đã lưu Figure 2 vào file: 'ket_qua_bai3_chuong4_cau5.png'")

    # CỬA SỔ 3 (FIGURE 3): YÊU CẦU 6 - CÂN BẰNG HISTOGRAM ẢNH MÀU (RGB & YCrCb)
    # So sánh: Ảnh gốc | Cân bằng RGB | Cân bằng YCrCb (Chuẩn tự nhiên)
    print("\n[Đồ họa 3] Vẽ Figure 3: Cân bằng Histogram cho ảnh màu (Yêu cầu 6)...")
    fig3, axes3 = plt.subplots(2, 3, figsize=(16, 9.5), facecolor="white")
    plt.suptitle("BÀI TẬP 3 (CHƯƠNG 4) - YÊU CẦU 6: CÂN BẰNG HISTOGRAM CHO ẢNH MÀU (RGB & YCrCb)",
                 fontsize=13, fontweight="bold", y=0.98)

    # Tính histogram cho 2 ảnh màu sau cân bằng
    hist_B_rgb, hist_G_rgb, hist_R_rgb = tinh_histogram_anh_mau(anh_mau_eq_rgb)
    hist_B_ycrcb, hist_G_ycrcb, hist_R_ycrcb = tinh_histogram_anh_mau(anh_mau_eq_ycrcb)

    # Hàng 1: 3 Ảnh
    axes3[0, 0].imshow(cv2.cvtColor(anh_mau, cv2.COLOR_BGR2RGB))
    axes3[0, 0].set_title("1. Ảnh màu gốc ban đầu", fontsize=11, fontweight="bold")
    axes3[0, 0].axis("off")

    axes3[0, 1].imshow(cv2.cvtColor(anh_mau_eq_rgb, cv2.COLOR_BGR2RGB))
    axes3[0, 1].set_title("2. Cân bằng trong không gian RGB\n(Cân bằng riêng 3 kênh -> Có thể ngả màu)",
                          fontsize=10.5, fontweight="bold", color="darkred")
    axes3[0, 1].axis("off")

    axes3[0, 2].imshow(cv2.cvtColor(anh_mau_eq_ycrcb, cv2.COLOR_BGR2RGB))
    axes3[0, 2].set_title("3. Cân bằng trong không gian YCrCb\n(Cân bằng kênh Y -> GIỮ NGUYÊN MÀU TỰ NHIÊN)",
                          fontsize=10.5, fontweight="bold", color="darkblue")
    axes3[0, 2].axis("off")

    # Hàng 2: Histogram tương ứng của 3 ảnh
    # Histogram ảnh màu gốc
    axes3[1, 0].plot(muc_xam, hist_R, color="red", label="R", linewidth=1.5)
    axes3[1, 0].plot(muc_xam, hist_G, color="green", label="G", linewidth=1.5)
    axes3[1, 0].plot(muc_xam, hist_B, color="blue", label="B", linewidth=1.5)
    axes3[1, 0].set_title("Histogram ảnh màu gốc", fontsize=10.5, fontweight="bold")
    axes3[1, 0].set_xlim([0, 256])
    axes3[1, 0].grid(True, linestyle="--", alpha=0.4)
    axes3[1, 0].legend(loc="upper left")

    # Histogram cân bằng RGB
    axes3[1, 1].plot(muc_xam, hist_R_rgb, color="red", label="R_eq", linewidth=1.5)
    axes3[1, 1].plot(muc_xam, hist_G_rgb, color="green", label="G_eq", linewidth=1.5)
    axes3[1, 1].plot(muc_xam, hist_B_rgb, color="blue", label="B_eq", linewidth=1.5)
    axes3[1, 1].set_title("Histogram cân bằng không gian RGB", fontsize=10.5, fontweight="bold", color="darkred")
    axes3[1, 1].set_xlim([0, 256])
    axes3[1, 1].grid(True, linestyle="--", alpha=0.4)
    axes3[1, 1].legend(loc="upper left")

    # Histogram cân bằng YCrCb
    axes3[1, 2].plot(muc_xam, hist_R_ycrcb, color="red", label="R_ycrcb", linewidth=1.5)
    axes3[1, 2].plot(muc_xam, hist_G_ycrcb, color="green", label="G_ycrcb", linewidth=1.5)
    axes3[1, 2].plot(muc_xam, hist_B_ycrcb, color="blue", label="B_ycrcb", linewidth=1.5)
    axes3[1, 2].set_title("Histogram cân bằng không gian YCrCb", fontsize=10.5, fontweight="bold", color="darkblue")
    axes3[1, 2].set_xlim([0, 256])
    axes3[1, 2].grid(True, linestyle="--", alpha=0.4)
    axes3[1, 2].legend(loc="upper left")

    fig3.tight_layout()
    fig3.subplots_adjust(top=0.90, hspace=0.25, wspace=0.20)
    fig3.savefig("ket_qua_bai3_chuong4_cau6.png", dpi=200, bbox_inches="tight")
    print("-> Đã lưu Figure 3 vào file: 'ket_qua_bai3_chuong4_cau6.png'")

    # Lưu các file ảnh kết quả độc lập để nộp bài
    thu_muc_luu = "ket_qua_bai3_chuong4"
    os.makedirs(thu_muc_luu, exist_ok=True)
    cv2.imwrite(os.path.join(thu_muc_luu, "1_anh_mau_512x512.png"), anh_mau)
    cv2.imwrite(os.path.join(thu_muc_luu, "2_anh_xam_trung_binh.png"), anh_xam)
    cv2.imwrite(os.path.join(thu_muc_luu, "3_anh_xam_can_bang.png"), anh_xam_eq)
    cv2.imwrite(os.path.join(thu_muc_luu, "4_anh_mau_can_bang_rgb.png"), anh_mau_eq_rgb)
    cv2.imwrite(os.path.join(thu_muc_luu, "5_anh_mau_can_bang_ycrcb.png"), anh_mau_eq_ycrcb)
    print(f"-> Đã xuất 5 ảnh kết quả chi tiết vào thư mục: '{thu_muc_luu}/'")

    print("\nĐang mở các cửa sổ đồ họa hiển thị kết quả...")
    plt.show()
    print("=" * 80)
    print("HOÀN THÀNH TOÀN BỘ 6 YÊU CẦU BÀI TẬP 3 CHƯƠNG 4!")
    print("=" * 80)

if __name__ == "__main__":
    main()
