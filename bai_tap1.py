import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. ĐỌC ẢNH VÀ TÁCH CÁC KÊNH MÀU RGB
img = cv2.imread("bien_xanh.jpg")
if img is None:
    raise FileNotFoundError("Không tìm thấy ảnh bien_xanh.jpg. Hãy kiểm tra đường dẫn!")

# OpenCV đọc theo thứ tự BGR, tách thành B, G, R
B, G, R = img[:, :, 0], img[:, :, 1], img[:, :, 2]
rgb = cv2.merge([R, G, B])
zeros = np.zeros_like(R)

# Hiển thị màu thực của từng kênh R, G, B
r_color = cv2.merge([R, zeros, zeros])
g_color = cv2.merge([zeros, G, zeros])
b_color = cv2.merge([zeros, zeros, B])

# Ép kiểu float32 để tính toán chính xác, không bị tràn số uint8
R_f = R.astype(np.float32)
G_f = G.astype(np.float32)
B_f = B.astype(np.float32)

# 2. CHUYỂN ĐỔI SANG ẢNH XÁM VÀ NHỊ PHÂN
# Công thức 1: Ảnh xám trung bình cộng: Gray = (R + G + B) / 3
gray_avg = ((R_f + G_f + B_f) / 3.0).clip(0, 255).astype(np.uint8)

# Công thức 2: Ảnh xám Luminosity: Gray = 0.299*R + 0.587*G + 0.114*B
gray_lum = (0.299 * R_f + 0.587 * G_f + 0.114 * B_f).clip(0, 255).astype(np.uint8)

# Ảnh nhị phân: Theo slide: mức xám 0–125 thành 0; 125–255 thành 1
binary_avg = np.where(gray_avg >= 125, 1, 0).astype(np.uint8)
binary_lum = np.where(gray_lum >= 125, 1, 0).astype(np.uint8)

# 3. CHUẨN HÓA RGB VỀ KHOẢNG [0, 1] ĐỂ TÍNH CMY, CMYK, HSV
r = R_f / 255.0
g = G_f / 255.0
b = B_f / 255.0

# 4. MÔ HÌNH CMY
# Công thức: C = 1 - r, M = 1 - g, Y = 1 - b (r, g, b thuộc [0, 1])
C = 1.0 - r
M = 1.0 - g
Y = 1.0 - b

C_u8 = (np.clip(C, 0, 1) * 255).astype(np.uint8)
M_u8 = (np.clip(M, 0, 1) * 255).astype(np.uint8)
Y_u8 = (np.clip(Y, 0, 1) * 255).astype(np.uint8)

# Hiển thị màu mô phỏng của các kênh CMY
c_color = cv2.merge([zeros, C_u8, C_u8])      # Cyan (xanh lơ)
m_color = cv2.merge([M_u8, zeros, M_u8])      # Magenta (hồng tím)
y_color = cv2.merge([Y_u8, Y_u8, zeros])      # Yellow (vàng)

# Ảnh tổng hợp CMY chuyển lại RGB: R = 1 - C, G = 1 - M, B = 1 - Y
cmy_rgb = cv2.merge([
    ((1.0 - C) * 255).astype(np.uint8),
    ((1.0 - M) * 255).astype(np.uint8),
    ((1.0 - Y) * 255).astype(np.uint8)
])

# 5. MÔ HÌNH CMYK
# Công thức: K = 1 - max(r, g, b)
# Khi K < 1: C' = (1 - r - K)/(1 - K), M' = (1 - g - K)/(1 - K), Y' = (1 - b - K)/(1 - K)
# Khi K = 1: C' = M' = Y' = 0
K = 1.0 - np.maximum.reduce([r, g, b])
denom = 1.0 - K

safe_denom = np.where(denom > 0, denom, 1.0)
C_prime = np.where(denom > 0, (1.0 - r - K) / safe_denom, 0.0)
M_prime = np.where(denom > 0, (1.0 - g - K) / safe_denom, 0.0)
Y_prime = np.where(denom > 0, (1.0 - b - K) / safe_denom, 0.0)

C_k = (np.clip(C_prime, 0, 1) * 255).astype(np.uint8)
M_k = (np.clip(M_prime, 0, 1) * 255).astype(np.uint8)
Y_k = (np.clip(Y_prime, 0, 1) * 255).astype(np.uint8)
K_u8 = (np.clip(K, 0, 1) * 255).astype(np.uint8)

# 6. MÔ HÌNH HSV
# Tính C_max, C_min, Delta rồi tính H, S, V
cmax = np.maximum.reduce([r, g, b])
cmin = np.minimum.reduce([r, g, b])
delta = cmax - cmin

H = np.zeros_like(cmax)
mask = delta > 0

mask_r = mask & (cmax == r)
mask_g = mask & (cmax == g) & (~mask_r)
mask_b = mask & (cmax == b) & (~mask_r) & (~mask_g)

H[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6)
H[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2)
H[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4)
H = (H + 360.0) % 360.0

S = np.where(cmax > 0, delta / np.where(cmax > 0, cmax, 1.0), 0.0)
V = cmax

h_display = (H / 2.0).astype(np.uint8)
s_display = (np.clip(S, 0, 1) * 255).astype(np.uint8)
v_display = (np.clip(V, 0, 1) * 255).astype(np.uint8)

# Tạo ảnh màu tổng hợp HSV
hsv_cv = cv2.merge([h_display, s_display, v_display])
hsv_rgb = cv2.cvtColor(hsv_cv, cv2.COLOR_HSV2RGB)

# 7. HIỂN THỊ KẾT QUẢ 
# --- CỬA SỔ 1: RGB, ẢNH XÁM & NHỊ PHÂN (2 hàng x 4 cột) ---
fig1 = plt.figure("Không gian RGB, Ảnh xám & Nhị phân", figsize=(15, 7.5))
fig1.suptitle("KÊNH RGB, ẢNH XÁM & ẢNH NHỊ PHÂN", fontsize=13, fontweight="bold", y=0.98)

plots1 = [
    # Hàng 1: RGB
    (rgb, "Ảnh gốc (RGB)", None, None, None),
    (r_color, "Kênh R (Red)", None, None, None),
    (g_color, "Kênh G (Green)", None, None, None),
    (b_color, "Kênh B (Blue)", None, None, None),

    # Hàng 2: Xám & Nhị phân
    (gray_avg, "Xám TB cộng\nGray = (R+G+B)/3", "gray", 0, 255),
    (gray_lum, "Xám Luminosity\nGray = 0.299R+0.587G+0.114B", "gray", 0, 255),
    (binary_avg, "Nhị phân từ Xám TB\n(Ngưỡng 125, giá trị 0-1)", "gray", 0, 1),
    (binary_lum, "Nhị phân từ Luminosity\n(Ngưỡng 125, giá trị 0-1)", "gray", 0, 1),
]

for i, (im, title, cmap, vmin, vmax) in enumerate(plots1, 1):
    ax = fig1.add_subplot(2, 4, i)
    if cmap is not None:
        ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        ax.imshow(im)
    ax.set_title(title, fontsize=10, pad=6)
    ax.axis("off")

fig1.subplots_adjust(top=0.88, bottom=0.06, left=0.05, right=0.95, hspace=0.35, wspace=0.2)


# --- CỬA SỔ 2: CÁC MÔ HÌNH CMY, CMYK, HSV (3 hàng x 4 cột) ---
fig2 = plt.figure("Không gian màu CMY, CMYK & HSV", figsize=(15, 9.5))
fig2.suptitle("CHUYỂN ĐỔI MÔ HÌNH MÀU CMY, CMYK & HSV", fontsize=13, fontweight="bold", y=0.98)

plots2 = [
    # Hàng 1: CMY
    (c_color, "CMY - Kênh C\nC = 1 - r", None, None, None),
    (m_color, "CMY - Kênh M\nM = 1 - g", None, None, None),
    (y_color, "CMY - Kênh Y\nY = 1 - b", None, None, None),
    (cmy_rgb, "CMY - Ảnh tổng hợp\n(Chuyển ngược lại RGB)", None, None, None),

    # Hàng 2: CMYK
    (C_k, "CMYK - Kênh C'\nC' = (1-r-K)/(1-K)", "gray", 0, 255),
    (M_k, "CMYK - Kênh M'\nM' = (1-g-K)/(1-K)", "gray", 0, 255),
    (Y_k, "CMYK - Kênh Y'\nY' = (1-b-K)/(1-K)", "gray", 0, 255),
    (K_u8, "CMYK - Kênh K\nK = 1 - max(r,g,b)", "gray", 0, 255),

    # Hàng 3: HSV
    (h_display, "HSV - Kênh H (Hue)\nTheo Cmax, Cmin, Delta", "gray", 0, 179),
    (s_display, "HSV - Kênh S (Saturation)\nS = Delta / Cmax", "gray", 0, 255),
    (v_display, "HSV - Kênh V (Value)\nV = Cmax", "gray", 0, 255),
    (hsv_rgb, "HSV - Ảnh màu tổng hợp\n(Từ H, S, V đã tính)", None, None, None),
]

for i, (im, title, cmap, vmin, vmax) in enumerate(plots2, 1):
    ax = fig2.add_subplot(3, 4, i)
    if cmap is not None:
        ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        ax.imshow(im)
    ax.set_title(title, fontsize=10, pad=6)
    ax.axis("off")

fig2.subplots_adjust(top=0.91, bottom=0.05, left=0.05, right=0.95, hspace=0.38, wspace=0.2)

print("Đã xử lý xong. Đang hiển thị 2 cửa sổ kết quả...")
plt.show()