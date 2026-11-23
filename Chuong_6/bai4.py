import os
import sys
import numpy as np
import cv2

temp_cache = os.path.join(os.environ.get("TEMP", "C:/Temp"), "matplotlib_cache")
os.makedirs(temp_cache, exist_ok=True)
os.environ["MPLCONFIGDIR"] = temp_cache

import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# PHẦN 1: THUẬT TOÁN GRABCUT TÁCH TIỀN CẢNH

def grabcut_segmentation_mat_na(image, rect, iter_count=5):
    """
    Áp dụng thuật toán GrabCut để phân đoạn tách đối tượng.
    Tham số:
        - image: Ảnh BGR kích thước (H, W, 3)
        - rect: Hộp giới hạn (x, y, w, h)
        - iter_count: Số lần lặp tối ưu hóa GMM và Min-Cut
    Trả về:
        - result_black_bg: Ảnh tiền cảnh trên nền đen
        - result_white_bg: Ảnh tiền cảnh trên nền trắng
        - mask_binary: Mặt nạ nhị phân tiền cảnh (255 = tiền cảnh, 0 = nền)
        - rect_valid: Hộp giới hạn hợp lệ đã chuẩn hóa
    """
    h, w = image.shape[:2]
    rx, ry, rw, rh = rect

    # Đảm bảo bounding box nằm bên trong ảnh và luôn có viền nền xung quanh
    margin = 5
    rx = max(margin, min(w - margin - 10, rx))
    ry = max(margin, min(h - margin - 10, ry))
    rw = max(10, min(w - margin - rx, rw))
    rh = max(10, min(h - margin - ry, rh))
    rect_valid = (int(rx), int(ry), int(rw), int(rh))

    # Khởi tạo ma trận mặt nạ ban đầu
    # 0 = Nền chắc chắn, 1 = Tiền cảnh chắc chắn, 2 = Nền có thể, 3 = Tiền cảnh có thể
    mask = np.zeros((h, w), dtype=np.uint8)

    # Khởi tạo các mảng trọng số cho mô hình GMM
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    # Áp dụng thuật toán GrabCut với khởi tạo bằng hình chữ nhật
    cv2.grabCut(image, mask, rect_valid, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_RECT)

    # Đánh dấu các pixel thuộc tiền cảnh (1 hoặc 3)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')

    # Mặt nạ nhị phân [0, 255]
    mask_binary = (mask2 * 255).astype(np.uint8)

    # Tiền cảnh trên nền đen 
    result_black_bg = image * mask2[:, :, np.newaxis]

    # Tiền cảnh trên nền trắng
    result_white_bg = result_black_bg.copy()
    result_white_bg[mask2 == 0] = [255, 255, 255]

    return result_black_bg, result_white_bg, mask_binary, rect_valid

# PHẦN 2: TỰ ĐỘNG XÁC ĐỊNH TỌA ĐỘ THEO TIÊU CHÍ MÀU SẮC (NHIỆM VỤ 2)

def tim_toa_do_theo_mau_do(image_bgr):
    """
    Nhiệm vụ 2: Tự động xác định tọa độ cần cắt theo tiêu chí màu sắc.
    Tiêu chí: Vùng màu đỏ / hồng (sắc tố da mặt và nón Lena).
    """
    h_img, w_img = image_bgr.shape[:2]

    b = image_bgr[:, :, 0].astype(int)
    g = image_bgr[:, :, 1].astype(int)
    r = image_bgr[:, :, 2].astype(int)

    mask_red = (r > 130) & ((r - g) > 25) & ((r - b) > 25) & (g > 50)
    mask_red_uint8 = (mask_red * 255).astype(np.uint8)

    # Đóng hình thái học để nối liền mảng màu
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_clean = cv2.morphologyEx(mask_red_uint8, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_contours = []
    for c in contours:
        area = cv2.contourArea(c)
        if area > 400:
            cx, cy, cw, ch = cv2.boundingRect(c)
            if cy > 40:
                valid_contours.append(c)

    if valid_contours:
        all_pts = np.vstack(valid_contours)
        x, y, w, h = cv2.boundingRect(all_pts)

        pad_x = 25
        pad_top = 80
        pad_bottom = 30

        x1 = max(15, x - pad_x)
        y1 = max(15, y - pad_top)
        x2 = min(w_img - 15, x + w + pad_x)
        y2 = min(h_img - 15, y + h + pad_bottom)

        rect_auto = (x1, y1, x2 - x1, y2 - y1)
        return rect_auto, mask_red_uint8

    return (50, 50, 300, 400), mask_red_uint8

# CHƯƠNG TRÌNH CHÍNH
def main():
    print("                  BÀI TẬP ÁP DỤNG 4: THUẬT TOÁN GRABCUT")
    print("=" * 80)

    # 1. Đường dẫn ảnh và tạo thư mục kết quả
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_name = "lena.jpg"
    img_path = os.path.join(base_dir, img_name)

    if not os.path.exists(img_path):
        img_path = os.path.join(os.path.dirname(base_dir), img_name)

    if not os.path.exists(img_path):
        print(f"[LỖI] Không tìm thấy file ảnh: {img_name}")
        return

    print(f"[1] Đang nạp ảnh: {img_path}")
    orig_img = cv2.imread(img_path)
    if orig_img is None:
        print("[LỖI] cv2.imread không đọc được ảnh.")
        return

    target_size = (512, 512)
    image_512 = cv2.resize(orig_img, target_size, interpolation=cv2.INTER_CUBIC)
    print(f"    - Kích thước ảnh sau chuẩn hóa: {image_512.shape[1]}x{image_512.shape[0]} pixels.")

    output_dir = os.path.join(base_dir, "ket_qua_bai4")
    os.makedirs(output_dir, exist_ok=True)
    print(f"    - Thư mục lưu kết quả: {output_dir}")

    cv2.imwrite(os.path.join(output_dir, "00_lena_512x512.png"), image_512)

    # NHIỆM VỤ 1: TÁCH VÙNG ẢNH THEO TỌA ĐỘ ĐỀ BÀI (50, 150, 400, 450)
    print("\n" + "=" * 80)
    print("NHIỆM VỤ 1: TÁCH VÙNG ẢNH THEO TỌA ĐỘ ĐỀ BÀI (50, 150, 400, 450)")
    print("=" * 80)

    # (50, 150, 400, 450) dạng (x1, y1, x2, y2) => x=50, y=150, w=350, h=300
    rect_task1 = (50, 150, 350, 300)
    print(f"[*] Bounding box Nhiệm vụ 1: (x={rect_task1[0]}, y={rect_task1[1]}, w={rect_task1[2]}, h={rect_task1[3]})")

    res_black1, res_white1, mask_bin1, valid_rect1 = grabcut_segmentation_mat_na(image_512, rect_task1)

    img_bbox1 = image_512.copy()
    cv2.rectangle(img_bbox1, (valid_rect1[0], valid_rect1[1]),
                  (valid_rect1[0] + valid_rect1[2], valid_rect1[1] + valid_rect1[3]), (0, 255, 0), 2)
    cv2.putText(img_bbox1, "BBox (50, 150, 400, 450)", (valid_rect1[0], valid_rect1[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    cv2.imwrite(os.path.join(output_dir, "01_nhiem_vu_1_bounding_box.png"), img_bbox1)
    cv2.imwrite(os.path.join(output_dir, "01_nhiem_vu_1_mask.png"), mask_bin1)
    cv2.imwrite(os.path.join(output_dir, "01_nhiem_vu_1_tach_doi_tuong_nen_den.png"), res_black1)
    cv2.imwrite(os.path.join(output_dir, "01_nhiem_vu_1_tach_doi_tuong_nen_trang.png"), res_white1)

    # NHIỆM VỤ 2: XÁC ĐỊNH TỌA ĐỘ CẦN CẮT ĐỂ TÁCH ĐỐI TƯỢNG THEO TIÊU CHÍ (MÀU ĐỎ)
    print("\n" + "=" * 80)
    print("NHIỆM VỤ 2: TỰ ĐỘNG XÁC ĐỊNH TỌA ĐỘ VÀ TÁCH ĐỐI TƯỢNG THEO TIÊU CHÍ MÀU ĐỎ")
    print("=" * 80)

    rect_red, mask_red = tim_toa_do_theo_mau_do(image_512)
    rx, ry, rw, rh = rect_red
    print(f"[*] Tiêu chí: Lọc vùng sắc tố Đỏ / Hồng (Khuôn mặt & Chiếc nón Lena).")
    print(f"    -> Tọa độ tự động tính được: x = {rx}, y = {ry}, width = {rw}, height = {rh}")

    res_black2, res_white2, mask_bin2, valid_rect2 = grabcut_segmentation_mat_na(image_512, rect_red)

    img_bbox2 = image_512.copy()
    cv2.rectangle(img_bbox2, (rx, ry), (rx + rw, ry + rh), (0, 0, 255), 2)
    cv2.putText(img_bbox2, f"Red BBox ({rx}, {ry}, {rw}, {rh})", (rx, max(20, ry - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    cv2.imwrite(os.path.join(output_dir, "02_nhiem_vu_2_mask_mau_do.png"), mask_red)
    cv2.imwrite(os.path.join(output_dir, "02_nhiem_vu_2_bounding_box_tu_dong.png"), img_bbox2)
    cv2.imwrite(os.path.join(output_dir, "02_nhiem_vu_2_mask_grabcut.png"), mask_bin2)
    cv2.imwrite(os.path.join(output_dir, "02_nhiem_vu_2_tach_doi_tuong_nen_den.png"), res_black2)
    cv2.imwrite(os.path.join(output_dir, "02_nhiem_vu_2_tach_doi_tuong_nen_trang.png"), res_white2)

    print("    [+] Đã lưu: 02_nhiem_vu_2_mask_mau_do.png")
    print("    [+] Đã lưu: 02_nhiem_vu_2_bounding_box_tu_dong.png")
    print("    [+] Đã lưu: 02_nhiem_vu_2_mask_grabcut.png")
    print("    [+] Đã lưu: 02_nhiem_vu_2_tach_doi_tuong_nen_den.png")
    print("    [+] Đã lưu: 02_nhiem_vu_2_tach_doi_tuong_nen_trang.png")

    # BIỂU ĐỒ TRỰC QUAN HÓA SO SÁNH TỔNG HỢP (MATPLOTLIB) - CĂN CHỈNH ĐẸP CHUẨN
    print("\n[*] Đang tổng hợp biểu đồ so sánh kết quả Bài 4 (căn chỉnh khoảng cách chuẩn)...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))

    # Hàng 1: Nhiệm vụ 1 (Tọa độ cố định)
    axes[0, 0].imshow(cv2.cvtColor(img_bbox1, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("1. Hộp bao đề bài (50, 150, 400, 450)", fontsize=11, fontweight="bold", pad=8)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(mask_bin1, cmap="gray")
    axes[0, 1].set_title("2. Mặt nạ GrabCut (Nhiệm vụ 1)", fontsize=11, fontweight="bold", pad=8)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(cv2.cvtColor(res_white1, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title("3. Tách đối tượng khuôn mặt (Nền trắng)", fontsize=11, fontweight="bold", pad=8)
    axes[0, 2].axis("off")

    # Hàng 2: Nhiệm vụ 2 (Tiêu chí màu đỏ tự động)
    axes[1, 0].imshow(cv2.cvtColor(img_bbox2, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"4. Hộp bao màu đỏ ({rx}, {ry}, {rw}, {rh})", fontsize=11, fontweight="bold", pad=8)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(mask_bin2, cmap="gray")
    axes[1, 1].set_title("5. Mặt nạ GrabCut (Nhiệm vụ 2)", fontsize=11, fontweight="bold", pad=8)
    axes[1, 1].axis("off")

    axes[1, 2].imshow(cv2.cvtColor(res_white2, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title("6. Tách trọn vẹn đối tượng màu đỏ (Nền trắng)", fontsize=11, fontweight="bold", pad=8)
    axes[1, 2].axis("off")

    plt.suptitle("KẾT QUẢ PHÂN ĐOẠN ẢNH BẰNG THUẬT TOÁN GRABCUT (CHƯƠNG 6 - BÀI 4)",
                 fontsize=14, fontweight="bold", y=0.98)

    # Căn lề chuẩn chỉ tránh chồng chéo chữ
    plt.subplots_adjust(left=0.04, right=0.96, top=0.91, bottom=0.04, hspace=0.25, wspace=0.18)

    chart_file = os.path.join(output_dir, "so_sanh_grabcut.png")
    plt.savefig(chart_file, dpi=200, bbox_inches="tight")
    print(f"[+] Đã lưu biểu đồ tổng hợp: {chart_file}")

    # ==========================================================================
    # HIỂN THỊ CỬA SỔ ẢNH (CĂN CHỈNH TỌA ĐỘ TRÁNH CHỒNG ĐÈ)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("[*] ĐANG HIỂN THỊ CỬA SỔ ẢNH KẾT QUẢ:")
    print("    - Cửa sổ OpenCV: Được xếp cạnh nhau thẳng hàng, không chồng đè.")
    print("    - Cửa sổ Matplotlib: Hiển thị 6 khung hình phân đoạn chi tiết.")
    print("    (Đóng cửa sổ hoặc nhấn phím bất kỳ trên bàn phím để kết thúc)")
    print("=" * 80)

    # Đặt tên và định vị các cửa sổ OpenCV nằm cạnh nhau thẳng hàng
    win1, win2, win3 = "1. Anh goc Lena (512x512)", "2. NV1: GrabCut (50, 150, 400, 450)", "3. NV2: GrabCut Mau Do (Slide 26)"

    cv2.namedWindow(win1, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win1, 360, 360)
    cv2.moveWindow(win1, 40, 60)
    cv2.imshow(win1, image_512)

    cv2.namedWindow(win2, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win2, 360, 360)
    cv2.moveWindow(win2, 420, 60)
    cv2.imshow(win2, res_black1)

    cv2.namedWindow(win3, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win3, 360, 360)
    cv2.moveWindow(win3, 800, 60)
    cv2.imshow(win3, res_black2)

    # Mở cửa sổ biểu đồ Matplotlib
    plt.show()

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n" + "=" * 80)
    print(">>> ĐÃ HOÀN THÀNH TẤT CẢ YÊU CẦU BÀI TẬP 4 (GRABCUT)! <<<")
    print("=" * 80)

if __name__ == "__main__":
    main()
