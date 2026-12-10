"""
Modül 2 — Fourier dönüşümü ile frekans uzayında filtreleme.   [Fourier Analizi, Nümerik Analiz]

Fikir:
    2B Ayrık Fourier Dönüşümü (DFT) görüntüyü farklı frekanslardaki
    sinüs/kosinüs dalgalarının toplamı olarak yazar:

        F(u, v) = Σ_x Σ_y f(x, y) · exp(-2πi (ux/M + vy/N))

    - Düşük frekanslar  -> görüntünün genel şekli, yumuşak geçişler
    - Yüksek frekanslar -> kenarlar, ince detaylar ve gürültü

    Filtreleme = F'yi bir maske H ile çarpıp ters dönüşüm almak:
        g = IFFT( H · FFT(f) )
    Konvolüsyon teoremi sayesinde bu, uzayda konvolüsyona eşdeğerdir
    ama FFT ile O(N² log N) sürede yapılır.
"""

import numpy as np


def spectrum(img: np.ndarray) -> np.ndarray:
    """Merkezlenmiş genlik spektrumu (log ölçekte, görselleştirme için)."""
    F = np.fft.fftshift(np.fft.fft2(img))
    return np.log1p(np.abs(F))


def _distance_grid(shape) -> np.ndarray:
    """Spektrumun merkezine olan uzaklık matrisi D(u, v)."""
    m, n = shape
    u = np.arange(m) - m // 2
    v = np.arange(n) - n // 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2)


def ideal_lowpass(shape, cutoff: float) -> np.ndarray:
    """İdeal alçak geçiren: D ≤ cutoff ise 1, değilse 0. Keskin kesim -> 'ringing' yapar."""
    return (_distance_grid(shape) <= cutoff).astype(float)


def gaussian_lowpass(shape, cutoff: float) -> np.ndarray:
    """Gauss alçak geçiren: H = exp(-D² / (2·cutoff²)). Yumuşak kesim -> ringing yok."""
    D = _distance_grid(shape)
    return np.exp(-(D ** 2) / (2.0 * cutoff ** 2))


def gaussian_highpass(shape, cutoff: float) -> np.ndarray:
    """Gauss yüksek geçiren = 1 - alçak geçiren. Kenarları ortaya çıkarır."""
    return 1.0 - gaussian_lowpass(shape, cutoff)


def apply_filter(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Maskeyi frekans uzayında uygular ve uzaysal görüntüye geri döner."""
    F = np.fft.fftshift(np.fft.fft2(img))
    g = np.fft.ifft2(np.fft.ifftshift(F * H))
    return np.real(g)


def find_periodic_peaks(img: np.ndarray, n_peaks: int = 2,
                        exclude_radius: int = 10) -> list:
    """Spektrumdaki (merkez hariç) en parlak noktaları bulur.

    Periyodik gürültü, spektrumda merkeze göre simetrik iki parlak nokta üretir.
    """
    S = np.abs(np.fft.fftshift(np.fft.fft2(img)))
    D = _distance_grid(img.shape)
    S = S.copy()
    S[D <= exclude_radius] = 0  # DC bileşenini ve düşük frekansları dışarıda bırak
    peaks = []
    for _ in range(n_peaks):
        idx = np.unravel_index(np.argmax(S), S.shape)
        peaks.append(idx)
        r0, c0 = idx
        S[max(r0 - 5, 0):r0 + 6, max(c0 - 5, 0):c0 + 6] = 0  # aynı tepeyi tekrar bulma
    return peaks


def notch_filter(shape, peaks: list, radius: float = 6.0) -> np.ndarray:
    """Verilen noktaların çevresini Gauss şeklinde sıfırlayan 'çentik' (notch) filtresi."""
    m, n = shape
    rr, cc = np.mgrid[0:m, 0:n]
    H = np.ones(shape)
    for (r0, c0) in peaks:
        d2 = (rr - r0) ** 2 + (cc - c0) ** 2
        H *= 1.0 - np.exp(-d2 / (2.0 * radius ** 2))
    return H
