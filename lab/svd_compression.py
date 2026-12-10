"""
Modül 1 — SVD (Tekil Değer Ayrışımı) ile görüntü sıkıştırma.   [Lineer Cebir]

Fikir:
    Her m x n matris A = U Σ V^T şeklinde yazılabilir.
    Σ'nın köşegenindeki σ1 ≥ σ2 ≥ ... ≥ 0 tekil değerlerdir.
    Sadece en büyük k tanesini tutarsak:

        A_k = Σ_{i=1}^{k} σ_i u_i v_i^T

    Eckart–Young teoremi: A_k, rankı k olan TÜM matrisler arasında
    A'ya (Frobenius normunda) en yakın olanıdır. Yani "en iyi" sıkıştırma budur.

Depolama:
    Orijinal: m*n sayı.  Rank-k: k*(m + n + 1) sayı (k tane u, k tane v, k tane σ).
"""

import numpy as np


def svd_decompose(img: np.ndarray):
    """Görüntüyü U, s, Vt olarak ayrıştırır (s: tekil değerler vektörü)."""
    U, s, Vt = np.linalg.svd(img, full_matrices=False)
    return U, s, Vt


def reconstruct(U: np.ndarray, s: np.ndarray, Vt: np.ndarray, k: int) -> np.ndarray:
    """İlk k tekil değeri kullanarak rank-k yaklaşımı kurar."""
    # U[:, :k] * s[:k]  -> her sütunu ilgili σ ile çarpar (broadcasting)
    return np.clip((U[:, :k] * s[:k]) @ Vt[:k, :], 0.0, 1.0)


def compression_ratio(m: int, n: int, k: int) -> float:
    """Orijinal boyut / sıkıştırılmış boyut."""
    return (m * n) / (k * (m + n + 1))


def energy_captured(s: np.ndarray, k: int) -> float:
    """İlk k tekil değerin taşıdığı 'enerji' oranı: Σσ_i² (i≤k) / Σσ_i²."""
    s2 = s ** 2
    return float(s2[:k].sum() / s2.sum())


def rank_for_energy(s: np.ndarray, target: float = 0.99) -> int:
    """Enerjinin en az `target` kadarını yakalamak için gereken en küçük k."""
    cum = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(cum, target) + 1)
