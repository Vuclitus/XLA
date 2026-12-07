# Xử Lý Ảnh & Thị Giác Máy Tính (XLA)

Bài Tập Môn Chuyên Đề Xử Lý Ảnh và Thị Giác Máy Tính.

Kho lưu trữ bài tập thực hành bằng Python, tập trung vào các thuật toán xử lý ảnh số cổ điển và ứng dụng thực tế sử dụng `OpenCV`, `NumPy` và `Matplotlib`.

---

## 1. Cấu trúc thư mục dự án

```text
XLA/
├── anh_bien.jpg                      # Ảnh mẫu tự nhiên (sử dụng cho Chương 6 - Bài 1)
├── anh_nhieu.jpg                     # Ảnh mẫu có nhiễu
├── bai_tap1.py                       # Bài tập cơ bản mở đầu
├── biendoi.py                        # Các phép biến đổi ảnh
├── bai_tap_chuong3.py                # Bài tập Chương 3 (lọc miền tần số)
├── bai3_chuong3.py                   # Bài 3 Chương 3 (lọc thông thấp/cao/dải)
├── bai3_chuong4.py                   # Bài 3 Chương 4 (Histogram & cân bằng sáng)
├── bai1_chuong5.py                   # Bài 1 Chương 5 (Tìm biên Sobel & Laplace 3x3, 5x5)
├── ket_qua_chi_tiet/                 # Kết quả xuất ra của các bài Chương 3
├── ket_qua_bai3_chuong4/             # Kết quả xuất ra của Chương 4
├── ket_qua_chuong5/                  # Kết quả xuất ra của Chương 5
│
├── Chuong_6/                         # Chương 6: Phân vùng (Phân lớp) ảnh
│   ├── lena.jpg                      # Ảnh mẫu Lena (sử dụng cho Bài 3 & Bài 4)
│   ├── bai_1.py                      # Bài 1: Phân cụm K-Means (k=3,4,6) & Region Growing
│   ├── bai3.py                       # Bài 3: Phân vùng cây tứ phân QuadTree (1024x1024)
│   ├── bai4.py                       # Bài 4: Phân đoạn tiền cảnh GrabCut (512x512)
│   ├── ket_qua_bai1/                 # Ảnh phân lớp & file so sánh đánh giá Bài 1
│   ├── ket_qua_bai3/                 # Ảnh lưới QuadTree, tái tạo màu & 1 ô vùng da Bài 3
│   └── ket_qua_bai4/                 # Ảnh bounding box, mask & tách nền GrabCut Bài 4
│
├── Chuong_7/                         # Bộ 7 bài toán xử lý ảnh ứng dụng (Intermediate)
│   ├── bai_1_quet_tai_lieu.py        # Bài 1: Quét và làm phẳng tài liệu (Perspective Transform)
│   ├── bai_2_dem_vat_the_watershed.py# Bài 2: Đếm vật thể dính nhau (Distance Transform & Watershed)
│   ├── bai_3_phat_hien_lan_duong.py  # Bài 3: Phát hiện làn đường (Canny + ROI + HoughLinesP)
│   ├── bai_4_khu_mo_wiener.py        # Bài 4: Khử mờ chuyển động & nhiễu (Wiener FFT + Bilateral)
│   ├── bai_5_xoa_vat_the_inpainting.py # Bài 5: Xóa vật thể thừa (HSV Mask + Telea Inpainting)
│   ├── bai_6_khop_dac_trung_orb.py   # Bài 6: Định vị sản phẩm bị xoay (ORB + RANSAC Homography)
│   ├── bai_7_theo_doi_chuyen_dong.py # Bài 7: Theo dõi chuyển động (MOG2 Background Subtraction)
│   └── ket_qua/                      # Toàn bộ ảnh kết quả trực quan của 7 bài tập
│
└── README.md                         # Tài liệu hướng dẫn dự án
```

---

## 2. Yêu cầu môi trường & Cài đặt

- **Python:** 3.10 trở lên
- **Thư viện cần thiết:**

```bash
pip install opencv-python numpy matplotlib
```

---

## 3. Nội dung chi tiết các phần chính

### Phần A: Các bài tập Chương 3 – Chương 5 (Thư mục gốc)
- **Chương 3 (`bai_tap_chuong3.py`, `bai3_chuong3.py`):** Biến đổi Fourier 2D, thiết kế bộ lọc thông thấp, thông cao, thông dải, chắn dải trên miền tần số.
- **Chương 4 (`bai3_chuong4.py`):** Tính Histogram, cân bằng Histogram trên ảnh xám và ảnh màu (RGB, YCrCb).
- **Chương 5 (`bai1_chuong5.py`):** Chuyển đổi ảnh xám, tích chập 2D thủ công, phát hiện biên bằng toán tử **Sobel** và **Laplace** (mặt nạ $3 \times 3$ và $5 \times 5$).

### Phần B: Chương 6 — Phân vùng (Phân lớp) ảnh (`Chuong_6/`)
1. **Bài 1 (`Chuong_6/bai_1.py`):**
   - Phân cụm ảnh màu [anh_bien.jpg](anh_bien.jpg) bằng **K-Means** với $k \in \{3, 4, 6\}$, lưu riêng từng lớp màu.
   - Lan tỏa vùng **Region Growing** từ 1–2 điểm hạt giống (hỗ trợ chọn tự động hoặc click chuột với `--interactive`).
   - So sánh đánh giá chi tiết về độ mịn và mức độ phụ thuộc tham số.
2. **Bài 3 (`Chuong_6/bai3.py`):**
   - Áp dụng cây tứ phân **QuadTree** trực tiếp trên ảnh màu [lena.jpg](Chuong_6/lena.jpg) ($1024 \times 1024$).
   - Cho phép chỉnh sửa `THRESHOLD` (hoặc truyền `--threshold`), tự động cập nhật số lượng vùng và hiển thị trực tiếp lên ảnh lưới; xuất riêng 1 ô vùng da mặt.
3. **Bài 4 (`Chuong_6/bai4.py`):**
   - Áp dụng **GrabCut** trên ảnh $512 \times 512$ để tách đối tượng theo tọa độ cho trước `(50, 150, 400, 450)` và tự động xác định bounding box theo tiêu chí vùng màu đỏ.

### Phần C: Chương 7 — Bộ 7 bài toán ứng dụng thực tế (`Chuong_7/`)
Mỗi bài tập đều **tự sinh ảnh/luồng khung hình giả lập**, có thể chạy độc lập ngay lập tức và tự động lưu ảnh kết quả vào `Chuong_7/ket_qua/`:

1. `bai_1_quet_tai_lieu.py` — Quét tài liệu chụp nghiêng, kéo phẳng bằng biến đổi phối cảnh và ngưỡng thích nghi.
2. `bai_2_dem_vat_the_watershed.py` — Tách và đếm chính xác các vật thể tròn dính nhau bằng Distance Transform & Watershed.
3. `bai_3_phat_hien_lan_duong.py` — Phát hiện và phủ vùng làn đường bằng Canny, ROI và `HoughLinesP`.
4. `bai_4_khu_mo_wiener.py` — Phục hồi ảnh biển số bị mờ chuyển động bằng bộ lọc Wiener (FFT 2D) và lọc song phương.
5. `bai_5_xoa_vat_the_inpainting.py` — Tự động tạo mask theo màu HSV và xóa chữ/vật thể thừa bằng `INPAINT_TELEA`.
6. `bai_6_khop_dac_trung_orb.py` — Trích xuất đặc trưng ORB, lọc cặp khớp Lowe's Ratio Test và định vị đối tượng xoay bằng RANSAC Homography.
7. `bai_7_theo_doi_chuyen_dong.py` — Tách nền thích nghi MOG2 và vẽ quỹ đạo các vật thể chuyển động qua chuỗi khung hình.

---

## 4. Hướng dẫn chạy nhanh

Chạy một bài tập bất kỳ từ thư mục gốc `d:\XLA`:

```bash
# Ví dụ chạy Chương 6
python "Chuong_6/bai_1.py"
python "Chuong_6/bai_1.py" --interactive
python "Chuong_6/bai3.py" --threshold 18
python "Chuong_6/bai4.py"

# Ví dụ chạy Chương 7
python "Chuong_7/bai_1_quet_tai_lieu.py"
python "Chuong_7/bai_2_dem_vat_the_watershed.py"
python "Chuong_7/bai_7_theo_doi_chuyen_dong.py"
```
