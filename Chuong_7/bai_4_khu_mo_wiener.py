# ==============================================================================
# BÀI 4: PHỤC HỒI ẢNH BỊ MỜ CHUYỂN ĐỘNG VÀ NHIỄU (WIENER DECONVOLUTION)
# Kỹ thuật: FFT 2D + Wiener Filter + Bilateral Filter
# ==============================================================================

import os
import sys
import cv2
import numpy as np

temp_cache = os.path.join(os.environ.get("TEMP", "C:/Temp"), "matplotlib_cache")
os.makedirs(temp_cache, exist_ok=True)
os.environ["MPLCONFIGDIR"] = temp_cache

import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def tao_kernel_mo_chuyen_dong(size=15, angle=0):
    """Tạo Point Spread Function (PSF) mô phỏng mờ chuyển động theo góc."""
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (size, size))
    kernel /= np.sum(kernel)
    return kernel


def tao_anh_bien_so_bi_mo(psf):
    """Tạo ảnh biển số sắc nét, sau đó làm mờ chuyển động và thêm nhiễu."""
    plate = np.full((220, 480), 235, dtype=np.uint8)
    cv2.rectangle(plate, (12, 12), (468, 208), 20, 6)
    cv2.putText(plate, "29A - 886.99", (45, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 15, 6)

    blurred = cv2.filter2D(plate.astype(np.float32), -1, psf)
    noise = np.random.normal(0, 3.5, blurred.shape)
    degraded = np.clip(blurred + noise, 0, 255).astype(np.uint8)
    return plate, degraded


def wiener_filter(img_blurred, psf, K=0.012):
    """Khôi phục ảnh mờ bằng bộ lọc Wiener trong miền tần số."""
    img_float = img_blurred.astype(np.float64) / 255.0
    h, w = img_float.shape

    psf_padded = np.zeros((h, w), dtype=np.float64)
    kh, kw = psf.shape
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -kh // 2, axis=0)
    psf_padded = np.roll(psf_padded, -kw // 2, axis=1)

    G = np.fft.fft2(img_float)
    H = np.fft.fft2(psf_padded)

    H_conj = np.conj(H)
    F_hat = (H_conj / (np.abs(H) ** 2 + K)) * G

    restored = np.real(np.fft.ifft2(F_hat))
    restored = np.clip(restored * 255.0, 0, 255).astype(np.uint8)

    # Lọc song phương giữ cạnh và giảm nhiễu hạt dư
    restored_clean = cv2.bilateralFilter(restored, d=5, sigmaColor=35, sigmaSpace=35)
    return restored_clean


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "ket_qua")
    os.makedirs(out_dir, exist_ok=True)

    psf = tao_kernel_mo_chuyen_dong(size=19, angle=5)
    img_clean, img_degraded = tao_anh_bien_so_bi_mo(psf)
    img_restored = wiener_filter(img_degraded, psf, K=0.012)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].imshow(img_clean, cmap="gray")
    axes[0].set_title("1. Ảnh gốc rõ nét")
    axes[1].imshow(img_degraded, cmap="gray")
    axes[1].set_title("2. Ảnh bị mờ chuyển động + nhiễu")
    axes[2].imshow(img_restored, cmap="gray")
    axes[2].set_title("3. Ảnh phục hồi (Wiener + Bilateral)")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "bai_4_khu_mo_wiener.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"[Bài 4] Đã lưu kết quả tại: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
