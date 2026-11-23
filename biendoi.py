import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import matplotlib.pyplot as plt

def doc_anh_rgb(duong_dan_anh):

    if not os.path.exists(duong_dan_anh):
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {duong_dan_anh}")
    
    img = plt.imread(duong_dan_anh)
    if img.ndim == 3 and img.shape[2] >= 3:
        img_rgb = img[:, :, :3]
    else:
        img_rgb = img
    if img_rgb.dtype == np.float32 or img_rgb.dtype == np.float64:
        img_rgb = np.clip(img_rgb * 255.0, 0, 255).astype(np.uint8)
    else:
        img_rgb = img_rgb.astype(np.uint8)
        
    return img_rgb


def chuyen_rgb_sang_xam(anh_rgb):

    h, w = anh_rgb.shape[:2]
    anh_xam = np.zeros((h, w), dtype=np.uint8)
    
    for i in range(h):
        for j in range(w):
            r = float(anh_rgb[i, j, 0])
            g = float(anh_rgb[i, j, 1])
            b = float(anh_rgb[i, j, 2])
            # Công thức Luminosity từ bài cũ
            muc_xam = 0.299 * r + 0.587 * g + 0.114 * b
            anh_xam[i, j] = int(min(255, max(0, round(muc_xam))))
            
    return anh_xam


def thay_doi_kich_thuoc(anh, chieu_cao_moi, chieu_rong_moi):
    h, w = anh.shape[:2]
    # Cắt ảnh vuông ở giữa để không bị méo tỉ lệ
    min_canh = min(h, w)
    start_y = (h - min_canh) // 2
    start_x = (w - min_canh) // 2
    anh_vuong = anh[start_y:start_y + min_canh, start_x:start_x + min_canh]
    
    # Tọa độ ánh xạ mẫu
    hang_idx = np.linspace(0, min_canh - 1, chieu_cao_moi).astype(int)
    cot_idx = np.linspace(0, min_canh - 1, chieu_rong_moi).astype(int)
    
    if anh.ndim == 2:
        anh_moi = np.zeros((chieu_cao_moi, chieu_rong_moi), dtype=anh.dtype)
        for i in range(chieu_cao_moi):
            for j in range(chieu_rong_moi):
                anh_moi[i, j] = anh_vuong[hang_idx[i], cot_idx[j]]
    else:
        anh_moi = np.zeros((chieu_cao_moi, chieu_rong_moi, anh.shape[2]), dtype=anh.dtype)
        for i in range(chieu_cao_moi):
            for j in range(chieu_rong_moi):
                anh_moi[i, j] = anh_vuong[hang_idx[i], cot_idx[j]]
                
    return anh_moi

def bien_doi_vung_pixel(anh_goc, x1, x2, y1, y2, gia_tri):

    ket_qua = anh_goc.copy()
    h, w = ket_qua.shape
    
    # Đảm bảo tọa độ không vượt quá giới hạn ảnh
    x_dau = max(0, min(x1, x2))
    x_cuoi = min(h, max(x1, x2))
    y_dau = max(0, min(y1, y2))
    y_cuoi = min(w, max(y1, y2))
    
    for x in range(x_dau, x_cuoi):
        for y in range(y_dau, y_cuoi):
            ket_qua[x, y] = gia_tri
            
    return ket_qua


def tao_mat_cat_khung_trang(anh_goc, scale=1.0):

    ket_qua = anh_goc.copy()
    h, w = ket_qua.shape
    
    # Tọa độ khung ngoài và khung trong (hỗ trợ scale theo kích thước ảnh)
    x_ngoai1, x_ngoai2 = int(75 * scale), int(185 * scale)
    y_ngoai1, y_ngoai2 = int(80 * scale), int(190 * scale)
    
    x_trong1, x_trong2 = int(95 * scale), int(165 * scale)
    y_trong1, y_trong2 = int(100 * scale), int(170 * scale)
    
    for x in range(x_ngoai1, x_ngoai2):
        for y in range(y_ngoai1, y_ngoai2):
            # Nếu pixel nằm trong khung ngoài nhưng KHÔNG nằm trong khung trong -> gán màu trắng (255)
            if not (x_trong1 <= x < x_trong2 and y_trong1 <= y < y_trong2):
                ket_qua[x, y] = 255
                
    return ket_qua


def tao_mat_cat_chu_thap_trang(anh_goc, scale=1.0):
    ket_qua = anh_goc.copy()
    h, w = ket_qua.shape
    
    # Thanh chữ nhật đứng
    x_v1, x_v2 = int(65 * scale), int(195 * scale)
    y_v1, y_v2 = int(105 * scale), int(165 * scale)
    
    # Thanh chữ nhật ngang
    x_h1, x_h2 = int(95 * scale), int(165 * scale)
    y_h1, y_h2 = int(75 * scale), int(195 * scale)
    
    for x in range(h):
        for y in range(w):
            # Nếu nằm trong thanh đứng HOẶC thanh ngang -> gán màu trắng (255)
            thuoc_thanh_doc = (x_v1 <= x < x_v2 and y_v1 <= y < y_v2)
            thuoc_thanh_ngang = (x_h1 <= x < x_h2 and y_h1 <= y < y_h2)
            if thuoc_thanh_doc or thuoc_thanh_ngang:
                ket_qua[x, y] = 255
                
    return ket_qua


def tao_mat_cat_khung_kep(anh_goc, scale=1.0):
  
    ket_qua = anh_goc.copy()
    h, w = ket_qua.shape
    
    # Khung đen bên ngoài
    x_den_ngoai1, x_den_ngoai2 = int(40 * scale), int(225 * scale)
    y_den_ngoai1, y_den_ngoai2 = int(45 * scale), int(225 * scale)
    x_den_trong1, x_den_trong2 = int(65 * scale), int(200 * scale)
    y_den_trong1, y_den_trong2 = int(70 * scale), int(200 * scale)
    
    # Khung trắng bên trong
    x_trang_ngoai1, x_trang_ngoai2 = int(75 * scale), int(185 * scale)
    y_trang_ngoai1, y_trang_ngoai2 = int(80 * scale), int(190 * scale)
    x_trang_trong1, x_trang_trong2 = int(95 * scale), int(165 * scale)
    y_trang_trong1, y_trang_trong2 = int(100 * scale), int(170 * scale)
    
    # Bước 1: Áp dụng khung đen ngoài
    for x in range(x_den_ngoai1, x_den_ngoai2):
        for y in range(y_den_ngoai1, y_den_ngoai2):
            if not (x_den_trong1 <= x < x_den_trong2 and y_den_trong1 <= y < y_den_trong2):
                ket_qua[x, y] = 0
                
    # Bước 2: Áp dụng khung trắng trong
    for x in range(x_trang_ngoai1, x_trang_ngoai2):
        for y in range(y_trang_ngoai1, y_trang_ngoai2):
            if not (x_trang_trong1 <= x < x_trang_trong2 and y_trang_trong1 <= y < y_trang_trong2):
                ket_qua[x, y] = 255
                
    return ket_qua

# 3. CHƯƠNG TRÌNH 

def main():
    duong_dan_anh = "bien_xanh.jpg"
    print("=" * 60)
    print(" BÀI TẬP 1: BIẾN ĐỔI VÙNG GIÁ TRỊ & MẶT CẮT TRÊN ẢNH XÁM")
    print("=" * 60)
    
    # 1. Đọc ảnh tự nhiên
    anh_mau_goc = doc_anh_rgb(duong_dan_anh)
    print(f"- Kích thước ảnh gốc: {anh_mau_goc.shape[1]}x{anh_mau_goc.shape[0]}")
    
    # 2. Chọn kích thước theo đề bài (256x256 hoặc 512x512)
    KICH_THUOC = 512  
    scale = KICH_THUOC / 256.0
    
    # Thu phóng ảnh màu về kích thước bài tập
    anh_mau_resized = thay_doi_kich_thuoc(anh_mau_goc, KICH_THUOC, KICH_THUOC)
    
    # Chuyển đổi sang ảnh xám bằng công thức Luminosity ở bài cũ
    print(f"- Đang chuyển đổi sang ảnh xám kích thước {KICH_THUOC}x{KICH_THUOC}...")
    anh_xam = chuyen_rgb_sang_xam(anh_mau_resized)
    
    # 3. Thực hiện các yêu cầu bài tập:
    # Tọa độ đề bài cho trên 256x256: x1=50, x2=150, y1=100, y2=170
    x1, x2 = int(50 * scale), int(150 * scale)
    y1, y2 = int(100 * scale), int(170 * scale)
    
    print("\n[Đang tính toán các mặt cắt...]")
    # Yêu cầu 1: Biến đổi vùng giá trị bằng 255
    y1_img = bien_doi_vung_pixel(anh_xam, x1, x2, y1, y2, gia_tri=255)
    print(f" [1] Đã tạo vùng giá trị = 255 (Trắng) tại X({x1},{x2}), Y({y1},{y2})")
    
    # Yêu cầu 2: Biến đổi vùng giá trị bằng 0
    y2_img = bien_doi_vung_pixel(anh_xam, x1, x2, y1, y2, gia_tri=0)
    print(f" [2] Đã tạo vùng giá trị = 0 (Đen) tại X({x1},{x2}), Y({y1},{y2})")
    
    # Yêu cầu 3: Biến đổi vùng giá trị bằng 128
    y3_img = bien_doi_vung_pixel(anh_xam, x1, x2, y1, y2, gia_tri=128)
    print(f" [3] Đã tạo vùng giá trị = 128 (Xám) tại X({x1},{x2}), Y({y1},{y2})")
    
    # Yêu cầu 4.1: Khung viền trắng
    y4_hinh1 = tao_mat_cat_khung_trang(anh_xam, scale=scale)
    print(" [4.1] Đã tạo mặt cắt Hình 1: Khung viền trắng")
    
    # Yêu cầu 4.2: Hình chữ thập trắng
    y4_hinh2 = tao_mat_cat_chu_thap_trang(anh_xam, scale=scale)
    print(" [4.2] Đã tạo mặt cắt Hình 2: Hình chữ thập trắng")
    
    # Yêu cầu 4.3: Khung viền kép đen - trắng
    y4_hinh3 = tao_mat_cat_khung_kep(anh_xam, scale=scale)
    print(" [4.3] Đã tạo mặt cắt Hình 3: Khung viền kép (Đen ngoài - Trắng trong)")
    
    # 4. Hiển thị tất cả kết quả trực quan bằng matplotlib
    fig = plt.figure(f"Biến đổi vùng ảnh ({KICH_THUOC}x{KICH_THUOC})", figsize=(15, 8))
    fig.suptitle(f"BÀI TẬP 1 - BIẾN ĐỔI VÙNG GIÁ TRỊ & MẶT CẮT TRÊN ẢNH XÁM ({KICH_THUOC}x{KICH_THUOC})",
                 fontsize=12, fontweight="bold", y=0.98)
    
    danh_sach_hien_thi = [
        (anh_xam, f"Ảnh xám gốc ({KICH_THUOC}x{KICH_THUOC})\nGray = 0.299R+0.587G+0.114B", "gray"),
        (y1_img, f"1. Vùng giá trị = 255 (Trắng)\nX({x1},{x2}), Y({y1},{y2})", "gray"),
        (y2_img, f"2. Vùng giá trị = 0 (Đen)\nX({x1},{x2}), Y({y1},{y2})", "gray"),
        (y3_img, f"3. Vùng giá trị = 128 (Xám)\nX({x1},{x2}), Y({y1},{y2})", "gray"),
        (y4_hinh1, "4. Hình 1: Khung viền trắng\n(Hollow White Frame)", "gray"),
        (y4_hinh2, "4. Hình 2: Hình chữ thập trắng\n(White Cross Shape)", "gray"),
        (y4_hinh3, "4. Hình 3: Khung viền kép\n(Đen ngoài - Trắng trong)", "gray"),
        (anh_mau_resized, f"Ảnh màu tự nhiên\n(bien_xanh.jpg {KICH_THUOC}x{KICH_THUOC})", None),
    ]
    
    for vi_tri, (anh, tieu_de, cmap) in enumerate(danh_sach_hien_thi, 1):
        ax = fig.add_subplot(2, 4, vi_tri)
        if cmap is not None:
            ax.imshow(anh, cmap=cmap, vmin=0, vmax=255)
        else:
            ax.imshow(anh)
        ax.set_title(tieu_de, fontsize=9.5, pad=6)
        ax.axis("off")
        
    fig.subplots_adjust(top=0.88, bottom=0.06, left=0.04, right=0.96, hspace=0.32, wspace=0.2)
    print("\nHoàn tất xử lý! Đang mở cửa sổ hiển thị kết quả...")
    plt.show()

if __name__ == "__main__":
    main()
