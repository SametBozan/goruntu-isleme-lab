"""
Ortak yardımcı fonksiyonlar: görüntü yükleme, gürültü ekleme ve kalite metrikleri.

Tüm görüntüler bu projede [0, 1] aralığında float64 numpy matrisi olarak tutulur.
Yani 512x512'lik gri bir görüntü = 512x512'lik bir reel sayı matrisi.
"""

import numpy as np
from skimage import data


def load_image(name: str = "camera") -> np.ndarray:
    """scikit-image ile gelen hazır test görüntülerinden birini [0,1] aralığında yükler."""
    img = getattr(data, name)()
    if img.ndim == 3:  # renkliyse griye çevir (standart luminans ağırlıkları)
        img = img[..., :3] @ np.array([0.299, 0.587, 0.114])
    return img.astype(np.float64) / 255.0


def add_gaussian_noise(img: np.ndarray, sigma: float = 0.08, seed: int = 0) -> np.ndarray:
    """Ortalaması 0, standart sapması sigma olan Gauss gürültüsü ekler."""
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0.0, sigma, img.shape), 0.0, 1.0)


def add_periodic_noise(img: np.ndarray, amplitude: float = 0.25,
                       fx: int = 40, fy: int = 25) -> np.ndarray:
    """Görüntüye sinüs dalgası şeklinde 'çizgili' (periyodik) gürültü ekler.

    Bu gürültü, Fourier uzayında birkaç parlak noktaya karşılık gelir;
    bu yüzden Fourier filtresiyle neredeyse kusursuz temizlenebilir.
    """
    m, n = img.shape
    y, x = np.mgrid[0:m, 0:n]
    wave = amplitude * np.sin(2 * np.pi * (fx * x / n + fy * y / m))
    return np.clip(img + wave, 0.0, 1.0)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Ortalama karesel hata (Mean Squared Error)."""
    return float(np.mean((a - b) ** 2))


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Tepe sinyal-gürültü oranı (dB). Yüksek = referansa daha yakın.

    PSNR = 10 * log10(MAX^2 / MSE), MAX = 1 (görüntüler [0,1] aralığında).
    """
    e = mse(reference, test)
    return float("inf") if e == 0 else 10.0 * np.log10(1.0 / e)


def ssim(reference: np.ndarray, test: np.ndarray) -> float:
    """Yapısal benzerlik indeksi (0..1). İnsan gözüne PSNR'den daha uyumludur."""
    from skimage.metrics import structural_similarity
    return float(structural_similarity(reference, test, data_range=1.0))


def entropy(img: np.ndarray, bins: int = 256) -> float:
    """Shannon entropisi (bit). Gri seviyeler ne kadar dengeli dağılırsa o kadar yüksek."""
    hist, _ = np.histogram(img, bins=bins, range=(0.0, 1.0))
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def rms_contrast(img: np.ndarray) -> float:
    """RMS kontrast = piksel değerlerinin standart sapması."""
    return float(np.std(img))
