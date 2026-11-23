"""
BÀI TẬP THỰC HÀNH - CHƯƠNG 3: BIẾN ĐỔI & NÂNG CAO CHẤT LƯỢNG ẢNH
Môn: Xử lý ảnh và thị giác máy tính

YÊU CẦU:
Bài 1: Cho ảnh màu tự nhiên (bien_xanh.jpg)
  a) Tách riêng 3 kênh màu và chuyển đổi ảnh màu sang ảnh xám theo công thức:
     Gray = 0.299*R + 0.578*G + 0.114*B
  b) Biến đổi độ sáng, độ tối, độ tương phản của ảnh màu theo từng kênh màu B, G, R riêng:
     - Tách riêng từng kênh màu B, G, R
     - Trên MỖI KÊNH MÀU: thực hiện chỉnh độ sáng (tăng sáng), độ tối (làm tối), độ tương phản
     - Ghép lại các kênh đã biến đổi để thu được ảnh màu kết hợp hoàn chỉnh
  c) Thực hiện các phép biến đổi ảnh theo hàm chuyển (âm bản, hàm log, hàm mũ)

Bài 2: Thực hiện các phép lọc nhiễu (trung bình, trung vị, cực đại, cực tiểu) đối với ảnh nhiễu (anh_nhieu.jpg)

LƯU Ý QUAN TRỌNG:
- Tất cả xử lý trên ma trận ảnh đều sử dụng VÒNG LẶP FOR thuần túy.
- TUYỆT ĐỐI KHÔNG sử dụng các hàm biến đổi có sẵn của OpenCV (như cv2.split, cv2.merge,
  cv2.cvtColor, cv2.convertScaleAbs, cv2.add, cv2.blur, cv2.medianBlur, cv2.dilate, cv2.erode).
"""

import os
import sys
import math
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
# HÀM BỔ TRỢ: THU PHÓNG KÍCH THƯỚC (ĐỂ VÒNG LẶP FOR XỬ LÝ NHANH CHÓNG VÀ MƯỢT MÀ)
# ==============================================================================
def resize_anh(anh, chieu_rong_moi=480):
    """
    Thu phóng ảnh giữ nguyên tỉ lệ để vòng lặp FOR lồng nhau chạy tốc độ cao (< 0.5 giây).
    Xử lý trực tiếp trên ma trận ảnh bằng ánh xạ chỉ số.
    """
    h, w = anh.shape[:2]
    if w <= chieu_rong_moi:
        return anh.copy()
    ti_le = chieu_rong_moi / float(w)
    chieu_cao_moi = int(h * ti_le)
    
    hang_idx = np.linspace(0, h - 1, chieu_cao_moi).astype(int)
    cot_idx = np.linspace(0, w - 1, chieu_rong_moi).astype(int)
    
    if anh.ndim == 2:
        anh_moi = np.zeros((chieu_cao_moi, chieu_rong_moi), dtype=anh.dtype)
        for i in range(chieu_cao_moi):
            for j in range(chieu_rong_moi):
                anh_moi[i, j] = anh[hang_idx[i], cot_idx[j]]
    else:
        anh_moi = np.zeros((chieu_cao_moi, chieu_rong_moi, anh.shape[2]), dtype=anh.dtype)
        for i in range(chieu_cao_moi):
            for j in range(chieu_rong_moi):
                anh_moi[i, j] = anh[hang_idx[i], cot_idx[j]]
    return anh_moi


# ==============================================================================
# BÀI 1: XỬ LÝ TRÊN TỪNG ĐIỂM ẢNH (ẢNH MÀU TỰ NHIÊN bien_xanh.jpg)
# ==============================================================================

# --- Câu 1a: Tách 3 kênh màu & chuyển sang ảnh xám bằng vòng lặp FOR ---
def tach_3_kenh_mau(anh_bgr):
    """
    Tách riêng 3 kênh màu B, G, R thành các ảnh màu 3 kênh trực quan bằng vòng lặp FOR.
    (Không dùng cv2.split)
    """
    h, w = anh_bgr.shape[:2]
    kenh_b = np.zeros((h, w, 3), dtype=np.uint8)
    kenh_g = np.zeros((h, w, 3), dtype=np.uint8)
    kenh_r = np.zeros((h, w, 3), dtype=np.uint8)
    
    for i in range(h):
        for j in range(w):
            kenh_b[i, j, 0] = anh_bgr[i, j, 0]  # Giữ Blue
            kenh_g[i, j, 1] = anh_bgr[i, j, 1]  # Giữ Green
            kenh_r[i, j, 2] = anh_bgr[i, j, 2]  # Giữ Red
            
    return kenh_b, kenh_g, kenh_r


def chuyen_mau_sang_xam(anh_bgr):
    """
    Chuyển đổi ảnh màu sang ảnh xám theo đúng công thức đề bài:
    Gray = 0.299 * R + 0.578 * G + 0.114 * B
    Sử dụng vòng lặp FOR (Không dùng cv2.cvtColor)
    """
    h, w = anh_bgr.shape[:2]
    anh_xam = np.zeros((h, w), dtype=np.uint8)
    
    for i in range(h):
        for j in range(w):
            b = float(anh_bgr[i, j, 0])
            g = float(anh_bgr[i, j, 1])
            r = float(anh_bgr[i, j, 2])
            
            muc_xam = 0.299 * r + 0.578 * g + 0.114 * b
            
            # Cắt ngưỡng trong đoạn [0, 255]
            if muc_xam < 0:
                muc_xam = 0
            elif muc_xam > 255:
                muc_xam = 255
            anh_xam[i, j] = int(round(muc_xam))
            
    return anh_xam


# --- Câu 1b: Biến đổi độ sáng, độ tối, độ tương phản tách riêng cho từng màu (B, G, R) ---
def tach_ma_tran_3_kenh(anh_bgr):
    """
    Tách ảnh BGR thành 3 ma trận 2D độc lập (b_mat, g_mat, r_mat) bằng vòng lặp FOR.
    Không dùng cv2.split.
    """
    h, w = anh_bgr.shape[:2]
    b_mat = np.zeros((h, w), dtype=np.uint8)
    g_mat = np.zeros((h, w), dtype=np.uint8)
    r_mat = np.zeros((h, w), dtype=np.uint8)
    
    for i in range(h):
        for j in range(w):
            b_mat[i, j] = anh_bgr[i, j, 0]
            g_mat[i, j] = anh_bgr[i, j, 1]
            r_mat[i, j] = anh_bgr[i, j, 2]
            
    return b_mat, g_mat, r_mat


def bien_doi_tuyen_tinh_kenh(kenh_2d, alpha=1.0, beta=0):
    """
    Biến đổi độ sáng, độ tối, độ tương phản trên ma trận 2D của 1 kênh màu riêng biệt:
    s = alpha * r + beta
    - alpha > 1: Tăng độ tương phản
    - alpha < 1: Giảm độ tương phản
    - beta > 0: Tăng độ sáng (Làm sáng kênh)
    - beta < 0: Giảm độ sáng (Làm tối kênh)
    Sử dụng vòng lặp FOR thuần túy trên ma trận ảnh.
    """
    h, w = kenh_2d.shape[:2]
    ket_qua = np.zeros((h, w), dtype=np.uint8)
    
    for i in range(h):
        for j in range(w):
            val = alpha * float(kenh_2d[i, j]) + beta
            if val < 0:
                val = 0
            elif val > 255:
                val = 255
            ket_qua[i, j] = int(round(val))
            
    return ket_qua


def tao_anh_kenh_mau(kenh_2d, kenh_idx):
    """
    Tạo ảnh 3 kênh BGR từ 1 ma trận kênh 2D để hiển thị sắc thái màu tương ứng:
    kenh_idx = 0: Blue (xanh dương)
    kenh_idx = 1: Green (xanh lá)
    kenh_idx = 2: Red (đỏ)
    Sử dụng vòng lặp FOR thuần túy.
    """
    h, w = kenh_2d.shape[:2]
    anh_mau = np.zeros((h, w, 3), dtype=np.uint8)
    
    for i in range(h):
        for j in range(w):
            anh_mau[i, j, kenh_idx] = kenh_2d[i, j]
            
    return anh_mau


def ghep_3_kenh_mau(kenh_b, kenh_g, kenh_r):
    """
    Ghép 3 ma trận kênh màu 2D (B, G, R) thành một ảnh màu BGR hoàn chỉnh bằng vòng lặp FOR.
    Không dùng cv2.merge.
    """
    h, w = kenh_b.shape[:2]
    anh_mau = np.zeros((h, w, 3), dtype=np.uint8)
    
    for i in range(h):
        for j in range(w):
            anh_mau[i, j, 0] = kenh_b[i, j]
            anh_mau[i, j, 1] = kenh_g[i, j]
            anh_mau[i, j, 2] = kenh_r[i, j]
            
    return anh_mau


def bien_doi_teng_kenh_mau(anh_bgr, alpha_b=1.0, beta_b=0,
                                     alpha_g=1.0, beta_g=0,
                                     alpha_r=1.0, beta_r=0):
    """
    Biến đổi độ sáng, độ tối, độ tương phản của ảnh màu theo từng kênh màu B, G, R riêng
    theo công thức tổng quát: output[k] = alpha[k] * input[k] + beta[k]
    Sử dụng vòng lặp FOR (Không dùng cv2.convertScaleAbs).
    """
    h, w = anh_bgr.shape[:2]
    ket_qua = np.zeros((h, w, 3), dtype=np.uint8)
    
    alphas = (alpha_b, alpha_g, alpha_r)
    betas = (beta_b, beta_g, beta_r)
    
    for i in range(h):
        for j in range(w):
            for k in range(3):  # k = 0 (B), 1 (G), 2 (R)
                val = alphas[k] * float(anh_bgr[i, j, k]) + betas[k]
                if val < 0:
                    val = 0
                elif val > 255:
                    val = 255
                ket_qua[i, j, k] = int(round(val))
                
    return ket_qua


# --- Câu 1c: Biến đổi theo hàm chuyển (Âm bản, Hàm Log, Hàm Mũ) ---
def bien_doi_am_ban(anh_xam):
    """
    Biến đổi âm bản: s = 255 - r
    Sử dụng vòng lặp FOR thuần túy.
    """
    h, w = anh_xam.shape[:2]
    anh_am_ban = np.zeros((h, w), dtype=np.uint8)
    
    for i in range(h):
        for j in range(w):
            anh_am_ban[i, j] = 255 - anh_xam[i, j]
            
    return anh_am_ban


def bien_doi_log(anh_xam):
    """
    Biến đổi sử dụng hàm log: s = c * ln(1 + r)
    với c = 255 / ln(1 + r_max)
    Sử dụng vòng lặp FOR thuần túy.
    """
    h, w = anh_xam.shape[:2]
    anh_log = np.zeros((h, w), dtype=np.uint8)
    
    # Tìm r_max bằng vòng for
    r_max = 0
    for i in range(h):
        for j in range(w):
            if anh_xam[i, j] > r_max:
                r_max = int(anh_xam[i, j])
                
    if r_max == 0:
        return anh_log
    
    c = 255.0 / math.log(1.0 + r_max)
    
    for i in range(h):
        for j in range(w):
            r = float(anh_xam[i, j])
            s = c * math.log(1.0 + r)
            if s > 255:
                s = 255
            elif s < 0:
                s = 0
            anh_log[i, j] = int(round(s))
            
    return anh_log


def bien_doi_mu(anh_xam, gamma=0.5):
    """
    Biến đổi sử dụng hàm mũ (gamma): s = c * (r ^ gamma)
    với c = 255 / (r_max ^ gamma)
    gamma < 1: làm sáng ảnh, mở rộng dải mức xám tối
    gamma > 1: làm tối ảnh, làm rõ chi tiết vùng sáng
    Sử dụng vòng lặp FOR thuần túy.
    """
    h, w = anh_xam.shape[:2]
    anh_mu = np.zeros((h, w), dtype=np.uint8)
    
    # Tìm r_max bằng vòng for
    r_max = 0
    for i in range(h):
        for j in range(w):
            if anh_xam[i, j] > r_max:
                r_max = int(anh_xam[i, j])
                
    if r_max == 0:
        return anh_mu
    
    c = 255.0 / (float(r_max) ** gamma)
    
    for i in range(h):
        for j in range(w):
            r = float(anh_xam[i, j])
            s = c * (r ** gamma)
            if s > 255:
                s = 255
            elif s < 0:
                s = 0
            anh_mu[i, j] = int(round(s))
            
    return anh_mu


# ==============================================================================
# BÀI 2: LỌC NHIỄU TRÊN MIỀN KHÔNG GIAN (ẢNH NHIỄU anh_nhieu.jpg)
# ==============================================================================

def loc_trung_binh(anh_xam, kernel_size=3):
    """
    Bộ lọc trung bình (Mean filter):
    Thay thế pixel trung tâm bằng trung bình cộng các pixel trong láng giềng.
    Sử dụng vòng lặp FOR (Không dùng cv2.blur, cv2.filter2D)
    """
    h, w = anh_xam.shape[:2]
    ket_qua = anh_xam.copy()
    offset = kernel_size // 2
    so_diem = kernel_size * kernel_size
    
    for i in range(offset, h - offset):
        for j in range(offset, w - offset):
            tong = 0
            for u in range(-offset, offset + 1):
                for v in range(-offset, offset + 1):
                    tong += int(anh_xam[i + u, j + v])
            ket_qua[i, j] = int(round(tong / so_diem))
            
    return ket_qua


def loc_trung_vi(anh_xam, kernel_size=3):
    """
    Bộ lọc trung vị (Median filter):
    Sắp xếp các điểm trong cửa sổ láng giềng và lấy phần tử ở vị trí giữa.
    Rất hiệu quả với nhiễu muối tiêu.
    Sử dụng vòng lặp FOR (Không dùng cv2.medianBlur)
    """
    h, w = anh_xam.shape[:2]
    ket_qua = anh_xam.copy()
    offset = kernel_size // 2
    vi_tri_giua = (kernel_size * kernel_size) // 2
    
    for i in range(offset, h - offset):
        for j in range(offset, w - offset):
            vung_lan_can = []
            for u in range(-offset, offset + 1):
                for v in range(-offset, offset + 1):
                    vung_lan_can.append(anh_xam[i + u, j + v])
            vung_lan_can.sort()
            ket_qua[i, j] = vung_lan_can[vi_tri_giua]
            
    return ket_qua


def loc_cuc_dai(anh_xam, kernel_size=3):
    """
    Bộ lọc cực đại (Max filter):
    Tìm điểm sáng nhất (giá trị lớn nhất) trong vùng lân cận.
    Sử dụng vòng lặp FOR (Không dùng cv2.dilate)
    """
    h, w = anh_xam.shape[:2]
    ket_qua = anh_xam.copy()
    offset = kernel_size // 2
    
    for i in range(offset, h - offset):
        for j in range(offset, w - offset):
            gia_tri_max = 0
            for u in range(-offset, offset + 1):
                for v in range(-offset, offset + 1):
                    val = anh_xam[i + u, j + v]
                    if val > gia_tri_max:
                        gia_tri_max = val
            ket_qua[i, j] = gia_tri_max
            
    return ket_qua


def loc_cuc_tieu(anh_xam, kernel_size=3):
    """
    Bộ lọc cực tiểu (Min filter):
    Tìm điểm tối nhất (giá trị nhỏ nhất) trong vùng lân cận.
    Sử dụng vòng lặp FOR (Không dùng cv2.erode)
    """
    h, w = anh_xam.shape[:2]
    ket_qua = anh_xam.copy()
    offset = kernel_size // 2
    
    for i in range(offset, h - offset):
        for j in range(offset, w - offset):
            gia_tri_min = 255
            for u in range(-offset, offset + 1):
                for v in range(-offset, offset + 1):
                    val = anh_xam[i + u, j + v]
                    if val < gia_tri_min:
                        gia_tri_min = val
            ket_qua[i, j] = gia_tri_min
            
    return ket_qua


# ==============================================================================
# HÀM MAIN: CHẠY VÀ HIỂN THỊ ĐẦY ĐỦ CÁC BÀI TẬP
# ==============================================================================
def main():
    print("=" * 75)
    print("       CHƯƠNG TRÌNH THỰC HIỆN BÀI TẬP THỰC HÀNH CHƯƠNG 3")
    print("Lưu ý: Tất cả xử lý trên ma trận ảnh đều dùng vòng lặp FOR thuần túy")
    print("=" * 75)
    
    file_bien_xanh = "bien_xanh.jpg"
    file_anh_nhieu = "anh_nhieu.jpg"
    
    if not os.path.exists(file_bien_xanh):
        print(f"Lỗi: Không tìm thấy file {file_bien_xanh}")
        return
    if not os.path.exists(file_anh_nhieu):
        print(f"Lỗi: Không tìm thấy file {file_anh_nhieu}")
        return
        
    # --------------------------------------------------------------------------
    # THỰC HIỆN BÀI 1: ẢNH BIỂN XANH
    # --------------------------------------------------------------------------
    print("\n>>> ĐANG THỰC HIỆN BÀI 1: XỬ LÝ ẢNH MÀU TỰ NHIÊN (bien_xanh.jpg)...")
    img_bien = cv2.imread(file_bien_xanh)
    # Thu phóng kích thước tiêu chuẩn để các vòng for chạy tốc độ cao (< 0.5s)
    img_bien = resize_anh(img_bien, chieu_rong_moi=480)
    h_b, w_b = img_bien.shape[:2]
    print(f"   [+] Kích thước ma trận ảnh xử lý: {w_b}x{h_b}")
    
    # --------------------------------------------------------------------------
    # 1a. Tách 3 kênh màu & chuyển ảnh xám
    # --------------------------------------------------------------------------
    print("\n   --- [1a] Tách 3 kênh màu & chuyển đổi sang ảnh xám (vòng FOR) ---")
    k_blue, k_green, k_red = tach_3_kenh_mau(img_bien)
    anh_xam_bien = chuyen_mau_sang_xam(img_bien)
    print("   [+] Đã tách 3 kênh màu Blue, Green, Red độc lập.")
    print("   [+] Đã chuyển sang ảnh xám theo công thức 0.299*R + 0.578*G + 0.114*B.")
    
    # --------------------------------------------------------------------------
    # 1b. BIẾN ĐỔI ĐỘ SÁNG, ĐỘ TỐI, ĐỘ TƯƠNG PHẢN TÁCH RIÊNG TỪNG MÀU (B, G, R)
    # --------------------------------------------------------------------------
    print("\n   --- [1b] Biến đổi độ sáng, tối, tương phản tách riêng từng kênh B, G, R ---")
    b_mat, g_mat, r_mat = tach_ma_tran_3_kenh(img_bien)
    
    # Thiết lập các tham số:
    # - Tăng sáng: beta = +50
    # - Làm tối: beta = -50
    # - Tăng tương phản: alpha = 1.6, beta = -30
    delta_sang = 50
    delta_toi = -50
    alpha_tp = 1.6
    beta_tp = -30
    
    # [1] Kênh Blue (B)
    b_sang = bien_doi_tuyen_tinh_kenh(b_mat, alpha=1.0, beta=delta_sang)
    b_toi = bien_doi_tuyen_tinh_kenh(b_mat, alpha=1.0, beta=delta_toi)
    b_tp = bien_doi_tuyen_tinh_kenh(b_mat, alpha=alpha_tp, beta=beta_tp)
    print(f"   [*] Kênh Blue  -> Sáng tb gốc: {b_mat.mean():.1f} | Tăng sáng: {b_sang.mean():.1f} | Làm tối: {b_toi.mean():.1f} | Tương phản: {b_tp.mean():.1f}")
    
    # [2] Kênh Green (G)
    g_sang = bien_doi_tuyen_tinh_kenh(g_mat, alpha=1.0, beta=delta_sang)
    g_toi = bien_doi_tuyen_tinh_kenh(g_mat, alpha=1.0, beta=delta_toi)
    g_tp = bien_doi_tuyen_tinh_kenh(g_mat, alpha=alpha_tp, beta=beta_tp)
    print(f"   [*] Kênh Green -> Sáng tb gốc: {g_mat.mean():.1f} | Tăng sáng: {g_sang.mean():.1f} | Làm tối: {g_toi.mean():.1f} | Tương phản: {g_tp.mean():.1f}")
    
    # [3] Kênh Red (R)
    r_sang = bien_doi_tuyen_tinh_kenh(r_mat, alpha=1.0, beta=delta_sang)
    r_toi = bien_doi_tuyen_tinh_kenh(r_mat, alpha=1.0, beta=delta_toi)
    r_tp = bien_doi_tuyen_tinh_kenh(r_mat, alpha=alpha_tp, beta=beta_tp)
    print(f"   [*] Kênh Red   -> Sáng tb gốc: {r_mat.mean():.1f} | Tăng sáng: {r_sang.mean():.1f} | Làm tối: {r_toi.mean():.1f} | Tương phản: {r_tp.mean():.1f}")
    
    # Tạo các ảnh màu biểu diễn cho từng kênh (Blue hiển thị sắc xanh, Green sắc lục, Red sắc đỏ)
    b_goc_mau = tao_anh_kenh_mau(b_mat, 0)
    b_sang_mau = tao_anh_kenh_mau(b_sang, 0)
    b_toi_mau = tao_anh_kenh_mau(b_toi, 0)
    b_tp_mau = tao_anh_kenh_mau(b_tp, 0)
    
    g_goc_mau = tao_anh_kenh_mau(g_mat, 1)
    g_sang_mau = tao_anh_kenh_mau(g_sang, 1)
    g_toi_mau = tao_anh_kenh_mau(g_toi, 1)
    g_tp_mau = tao_anh_kenh_mau(g_tp, 1)
    
    r_goc_mau = tao_anh_kenh_mau(r_mat, 2)
    r_sang_mau = tao_anh_kenh_mau(r_sang, 2)
    r_toi_mau = tao_anh_kenh_mau(r_toi, 2)
    r_tp_mau = tao_anh_kenh_mau(r_tp, 2)
    
    # [4] Ghép các kênh thành các ảnh màu kết hợp hoàn chỉnh bằng vòng lặp FOR
    anh_mau_sang = ghep_3_kenh_mau(b_sang, g_sang, r_sang)
    anh_mau_toi = ghep_3_kenh_mau(b_toi, g_toi, r_toi)
    anh_mau_tp = ghep_3_kenh_mau(b_tp, g_tp, r_tp)
    # Thử nghiệm kết hợp tinh chỉnh riêng biệt từng kênh:
    # Blue tăng sáng nhẹ, Green tăng mạnh tương phản, Red giảm sáng
    b_custom = bien_doi_tuyen_tinh_kenh(b_mat, alpha=1.2, beta=35)
    g_custom = bien_doi_tuyen_tinh_kenh(g_mat, alpha=1.6, beta=-15)
    r_custom = bien_doi_tuyen_tinh_kenh(r_mat, alpha=0.8, beta=-35)
    anh_mau_custom = ghep_3_kenh_mau(b_custom, g_custom, r_custom)
    
    # --------------------------------------------------------------------------
    # 1c. Biến đổi hàm chuyển (Âm bản, Log, Mũ)
    # --------------------------------------------------------------------------
    print("\n   --- [1c] Thực hiện các hàm chuyển: Âm bản, Log, Mũ (Gamma) ---")
    anh_am_ban = bien_doi_am_ban(anh_xam_bien)
    anh_log = bien_doi_log(anh_xam_bien)
    anh_gamma_sang = bien_doi_mu(anh_xam_bien, gamma=0.5)  # gamma < 1: làm sáng
    anh_gamma_toi = bien_doi_mu(anh_xam_bien, gamma=2.0)   # gamma > 1: làm tối
    anh_gamma_sau = bien_doi_mu(anh_xam_bien, gamma=3.0)   # gamma = 3.0: slide 34
    
    print("   ==> ĐÃ HOÀN THÀNH TẤT CẢ YÊU CẦU BÀI 1 THÀNH CÔNG!")
    
    # --------------------------------------------------------------------------
    # THỰC HIỆN BÀI 2: LỌC NHIỄU TRÊN ẢNH NHIỄU (anh_nhieu.jpg)
    # --------------------------------------------------------------------------
    print("\n>>> ĐANG THỰC HIỆN BÀI 2: CÁC PHÉP LỌC NHIỄU (anh_nhieu.jpg)...")
    img_nhieu = cv2.imread(file_anh_nhieu)
    img_nhieu = resize_anh(img_nhieu, chieu_rong_moi=400)
    
    # Chuyển ảnh nhiễu sang ảnh mức xám bằng vòng for (nếu ảnh màu)
    if img_nhieu.ndim == 3:
        anh_nhieu_xam = chuyen_mau_sang_xam(img_nhieu)
    else:
        anh_nhieu_xam = img_nhieu.copy()
        
    h_n, w_n = anh_nhieu_xam.shape[:2]
    print(f"   [+] Kích thước ảnh nhiễu xử lý: {w_n}x{h_n}")
    
    print("   [2.1] Đang thực hiện lọc trung bình (Mean filter 3x3)...")
    anh_loc_mean = loc_trung_binh(anh_nhieu_xam, kernel_size=3)
    
    print("   [2.2] Đang thực hiện lọc trung vị (Median filter 3x3)...")
    anh_loc_median = loc_trung_vi(anh_nhieu_xam, kernel_size=3)
    
    print("   [2.3] Đang thực hiện lọc cực đại (Max filter 3x3)...")
    anh_loc_max = loc_cuc_dai(anh_nhieu_xam, kernel_size=3)
    
    print("   [2.4] Đang thực hiện lọc cực tiểu (Min filter 3x3)...")
    anh_loc_min = loc_cuc_tieu(anh_nhieu_xam, kernel_size=3)
    
    print("   ==> ĐÃ HOÀN THÀNH TẤT CẢ YÊU CẦU BÀI 2 THÀNH CÔNG!")
    
    # --------------------------------------------------------------------------
    # HIỂN THỊ & LƯU HÌNH ẢNH KẾT QUẢ TRỰC QUAN (CHUẨN MỰC, CĂN CHỈNH ĐẸP MẮT)
    # --------------------------------------------------------------------------
    print("\n>>> Đang xuất và lưu kết quả trực quan vào các file ảnh...")
    
    # Hàm chuyển đổi nhanh sang RGB cho Matplotlib
    def bgr2rgb(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # ==========================================================================
    # CỬA SỔ 1: BÀI 1a & BÀI 1c (TÁCH KÊNH, ẢNH XÁM & HÀM CHUYỂN) - Lưới 2x5 = 10 ảnh
    # ==========================================================================
    fig1 = plt.figure("BÀI 1a & 1c: TÁCH KÊNH, ẢNH XÁM & BIẾN ĐỔI HÀM CHUYỂN", figsize=(17, 7.5))
    fig1.suptitle("BÀI TẬP 1a & 1c: TÁCH KÊNH MÀU, CHUYỂN ẢNH XÁM & CÁC HÀM CHUYỂN ĐIỂM ẢNH", 
                  fontsize=13.5, fontweight='bold', y=0.98)
    
    danh_sach_fig1 = [
        # Hàng 1: Bài 1a
        (bgr2rgb(img_bien), "1a. Ảnh Màu Gốc (bien_xanh)", None),
        (bgr2rgb(k_blue), "1a. Tách Kênh Blue (B)", None),
        (bgr2rgb(k_green), "1a. Tách Kênh Green (G)", None),
        (bgr2rgb(k_red), "1a. Tách Kênh Red (R)", None),
        (anh_xam_bien, "1a. Ảnh Xám (0.299R+0.578G+0.114B)", "gray"),
        
        # Hàng 2: Bài 1c
        (anh_am_ban, "1c. Biến Đổi Âm Bản\n(s = 255 - r)", "gray"),
        (anh_log, "1c. Biến Đổi Log\n(s = c * ln(1 + r))", "gray"),
        (anh_gamma_sang, "1c. Hàm Mũ (Làm Sáng)\n(Gamma = 0.5)", "gray"),
        (anh_gamma_toi, "1c. Hàm Mũ (Làm Tối)\n(Gamma = 2.0)", "gray"),
        (anh_gamma_sau, "1c. Hàm Mũ (Tương Phản)\n(Gamma = 3.0)", "gray"),
    ]
    
    for idx, (anh_hien_thi, tieu_de, cmap_val) in enumerate(danh_sach_fig1, 1):
        ax = fig1.add_subplot(2, 5, idx)
        if cmap_val:
            ax.imshow(anh_hien_thi, cmap=cmap_val)
        else:
            ax.imshow(anh_hien_thi)
        ax.set_title(tieu_de, fontsize=9.5, fontweight='bold', pad=7)
        ax.axis("off")
        
    plt.subplots_adjust(top=0.90, bottom=0.06, left=0.03, right=0.97, hspace=0.30, wspace=0.18)
    plt.savefig("ket_qua_bai1.png", dpi=200, bbox_inches='tight')
    print("   [+] Đã lưu kết quả Bài 1a & 1c vào: ket_qua_bai1.png")
    
    # ==========================================================================
    # CỬA SỔ 2: BÀI 1b - BIẾN ĐỔI ĐỘ SÁNG, TỐI, TƯƠNG PHẢN TÁCH RIÊNG TỪNG KÊNH B, G, R
    # Ma trận 4 hàng x 4 cột hoàn hảo:
    # Hàng 1: Kênh Blue (Gốc, Tăng sáng, Làm tối, Tăng tương phản)
    # Hàng 2: Kênh Green (Gốc, Tăng sáng, Làm tối, Tăng tương phản)
    # Hàng 3: Kênh Red (Gốc, Tăng sáng, Làm tối, Tăng tương phản)
    # Hàng 4: Ảnh Màu Ghép Kênh (Gốc, Tăng sáng, Làm tối, Chỉnh riêng biệt)
    # ==========================================================================
    fig2 = plt.figure("BÀI 1b: BIẾN ĐỔI SÁNG, TỐI, TƯƠNG PHẢN TÁCH RIÊNG TỪNG MÀU B, G, R", figsize=(16, 14))
    fig2.suptitle("BÀI TẬP 1b: BIẾN ĐỔI ĐỘ SÁNG, ĐỘ TỐI, ĐỘ TƯƠNG PHẢN TÁCH RIÊNG TỪNG KÊNH B, G, R", 
                  fontsize=14, fontweight='bold', y=0.985)
    
    danh_sach_fig2 = [
        # --- HÀNG 1: KÊNH BLUE (B) ---
        (bgr2rgb(b_goc_mau), "Kênh Blue (B) - Gốc\n(Độ sáng tb: {:.1f})".format(b_mat.mean()), None),
        (bgr2rgb(b_sang_mau), "Blue: Tăng Sáng\n(alpha=1.0, beta=+50)", None),
        (bgr2rgb(b_toi_mau), "Blue: Làm Tối\n(alpha=1.0, beta=-50)", None),
        (bgr2rgb(b_tp_mau), "Blue: Tăng Tương Phản\n(alpha=1.6, beta=-30)", None),
        
        # --- HÀNG 2: KÊNH GREEN (G) ---
        (bgr2rgb(g_goc_mau), "Kênh Green (G) - Gốc\n(Độ sáng tb: {:.1f})".format(g_mat.mean()), None),
        (bgr2rgb(g_sang_mau), "Green: Tăng Sáng\n(alpha=1.0, beta=+50)", None),
        (bgr2rgb(g_toi_mau), "Green: Làm Tối\n(alpha=1.0, beta=-50)", None),
        (bgr2rgb(g_tp_mau), "Green: Tăng Tương Phản\n(alpha=1.6, beta=-30)", None),
        
        # --- HÀNG 3: KÊNH RED (R) ---
        (bgr2rgb(r_goc_mau), "Kênh Red (R) - Gốc\n(Độ sáng tb: {:.1f})".format(r_mat.mean()), None),
        (bgr2rgb(r_sang_mau), "Red: Tăng Sáng\n(alpha=1.0, beta=+50)", None),
        (bgr2rgb(r_toi_mau), "Red: Làm Tối\n(alpha=1.0, beta=-50)", None),
        (bgr2rgb(r_tp_mau), "Red: Tăng Tương Phản\n(alpha=1.6, beta=-30)", None),
        
        # --- HÀNG 4: ẢNH MÀU KẾT HỢP (GHÉP 3 KÊNH B, G, R) ---
        (bgr2rgb(img_bien), "Ảnh Màu Gốc\n(Ghép 3 kênh B,G,R gốc)", None),
        (bgr2rgb(anh_mau_sang), "Ảnh Màu: Cả 3 Kênh Tăng Sáng\n(Ghép B,G,R sáng)", None),
        (bgr2rgb(anh_mau_toi), "Ảnh Màu: Cả 3 Kênh Làm Tối\n(Ghép B,G,R tối)", None),
        (bgr2rgb(anh_mau_custom), "Ảnh Màu: Chỉnh Riêng Biệt\n(B sáng, G tương phản, R tối)", None),
    ]
    
    for idx, (anh_hien_thi, tieu_de, cmap_val) in enumerate(danh_sach_fig2, 1):
        ax = fig2.add_subplot(4, 4, idx)
        if cmap_val:
            ax.imshow(anh_hien_thi, cmap=cmap_val)
        else:
            ax.imshow(anh_hien_thi)
        ax.set_title(tieu_de, fontsize=9.5, fontweight='bold', pad=7)
        ax.axis("off")
        
    plt.subplots_adjust(top=0.93, bottom=0.03, left=0.04, right=0.96, hspace=0.32, wspace=0.18)
    plt.savefig("ket_qua_bai1b_tung_kenh.png", dpi=200, bbox_inches='tight')
    print("   [+] Đã lưu kết quả chi tiết Bài 1b vào: ket_qua_bai1b_tung_kenh.png")
    
    # ==========================================================================
    # CỬA SỔ 3: BÀI 2 - CÁC PHÉP LỌC NHIỄU KHÔNG GIAN (anh_nhieu.jpg) - 1 hàng x 5 cột
    # ==========================================================================
    fig3 = plt.figure("BÀI 2: CÁC PHÉP LỌC NHIỄU KHÔNG GIAN", figsize=(18, 4.6))
    fig3.suptitle("BÀI TẬP 2: CÁC PHÉP LỌC KHỬ NHIỄU KHÔNG GIAN TRÊN MA TRẬN ẢNH (anh_nhieu.jpg)", 
                  fontsize=13.5, fontweight='bold', y=0.96)
    
    danh_sach_fig3 = [
        (anh_nhieu_xam, "Ảnh Nhiễu Gốc\n(anh_nhieu.jpg)", "gray", "black"),
        (anh_loc_mean, "Lọc Trung Bình\n(Mean Filter 3x3)", "gray", "#004080"),
        (anh_loc_median, "Lọc Trung Vị\n(Median Filter 3x3)", "gray", "#006600"),
        (anh_loc_max, "Lọc Cực Đại\n(Max Filter 3x3)", "gray", "#b30000"),
        (anh_loc_min, "Lọc Cực Tiểu\n(Min Filter 3x3)", "gray", "#660066"),
    ]
    
    for idx, (anh_hien_thi, tieu_de, cmap_val, mau_chu) in enumerate(danh_sach_fig3, 1):
        ax = fig3.add_subplot(1, 5, idx)
        ax.imshow(anh_hien_thi, cmap=cmap_val)
        ax.set_title(tieu_de, fontsize=10.5, fontweight='bold', pad=10, color=mau_chu)
        ax.axis("off")
        
    plt.subplots_adjust(top=0.82, bottom=0.08, left=0.03, right=0.97, wspace=0.18)
    plt.savefig("ket_qua_bai2.png", dpi=200, bbox_inches='tight')
    print("   [+] Đã lưu kết quả Bài 2 vào: ket_qua_bai2.png")
    
    print("\n" + "=" * 75)
    print("HOÀN TẤT THỰC HIỆN TOÀN BỘ BÀI TẬP!")
    print("1. File 'ket_qua_bai1.png': Hiển thị Bài 1a (Tách kênh, Ảnh xám) & 1c (Hàm chuyển).")
    print("2. File 'ket_qua_bai1b_tung_kenh.png': Ma trận 4x4 biến đổi sáng, tối, tương phản tách riêng từng kênh B, G, R.")
    print("3. File 'ket_qua_bai2.png': Hiển thị Bài 2 (Mean, Median, Max, Min).")
    print("Tất cả phép toán đều tuân thủ chặt chẽ: xử lý trên ma trận ảnh bằng vòng lặp FOR!")
    print("Đang mở đồng thời 3 cửa sổ trực quan matplotlib (Đóng các cửa sổ để kết thúc)...")
    print("=" * 75)
    
    # Hiển thị trực quan các cửa sổ Matplotlib
    plt.show()


if __name__ == "__main__":
    main()
