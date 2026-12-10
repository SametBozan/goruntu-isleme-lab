"""
Modül 3 — Kısmi diferansiyel denklemlerle gürültü azaltma.   [KDD, Nümerik Analiz 2]

(a) Isı denklemi (izotropik difüzyon)
        ∂u/∂t = Δu = u_xx + u_yy,     u(x, y, 0) = gürültülü görüntü

    Fiziksel yorum: Piksel değerleri "sıcaklık" gibi davranır, sıcak
    noktalar (gürültü) zamanla çevresine yayılarak düzleşir.
    Isı denklemini t süresi çözmek = σ = √(2t) olan Gauss bulanıklığına eşdeğerdir.

    Açık (explicit) sonlu farklar şeması (Δx = Δy = 1):
        u^{n+1}_{i,j} = u^n_{i,j} + λ (u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1} - 4u_{i,j})
        λ = Δt / Δx²

    KARARLILIK (von Neumann analizi): 2B'de şema ancak λ ≤ 1/4 ise kararlıdır.
    λ > 1/4 seçilirse hatalar her adımda büyür ve çözüm patlar.

(b) Perona–Malik (anizotropik difüzyon)
        ∂u/∂t = div( c(|∇u|) ∇u ),    c(s) = 1 / (1 + (s/K)²)

    Gradyanın büyük olduğu yerlerde (kenarlar) c ≈ 0 -> difüzyon durur, kenar korunur.
    Düz bölgelerde c ≈ 1 -> ısı denklemi gibi davranır, gürültü silinir.
"""

import numpy as np


def _neighbour_diffs(u: np.ndarray):
    """Kuzey, güney, doğu, batı komşularıyla farklar (Neumann sınır koşulu: kenarda türev 0)."""
    p = np.pad(u, 1, mode="edge")
    dN = p[:-2, 1:-1] - u
    dS = p[2:, 1:-1] - u
    dE = p[1:-1, 2:] - u
    dW = p[1:-1, :-2] - u
    return dN, dS, dE, dW


def heat_step(u: np.ndarray, lam: float) -> np.ndarray:
    """Isı denkleminin tek bir açık Euler adımı."""
    dN, dS, dE, dW = _neighbour_diffs(u)
    return u + lam * (dN + dS + dE + dW)  # dN+dS+dE+dW = 5 noktalı Laplasyen


def heat_diffusion(img: np.ndarray, n_iter: int, lam: float = 0.25,
                   reference: np.ndarray = None, check_stability: bool = True):
    """Isı denklemini n_iter adım çözer.

    reference verilirse her adımdaki PSNR'yi de döndürür (en iyi durma anını bulmak için).
    """
    if check_stability and lam > 0.25:
        raise ValueError(f"λ = {lam} > 0.25: açık şema kararsız olur.")
    u = img.copy()
    history = []
    for _ in range(n_iter):
        u = heat_step(u, lam)
        if reference is not None:
            history.append(_psnr(reference, u))
    return u, history


def perona_malik(img: np.ndarray, n_iter: int, K: float = 0.08, lam: float = 0.2,
                 reference: np.ndarray = None):
    """Perona–Malik anizotropik difüzyonu (kenar koruyan gürültü azaltma)."""
    u = img.copy()
    history = []
    c = lambda d: 1.0 / (1.0 + (d / K) ** 2)  # iletim (conductance) fonksiyonu
    for _ in range(n_iter):
        dN, dS, dE, dW = _neighbour_diffs(u)
        u = u + lam * (c(dN) * dN + c(dS) * dS + c(dE) * dE + c(dW) * dW)
        if reference is not None:
            history.append(_psnr(reference, u))
    return u, history


def instability_demo(img: np.ndarray, lam: float = 0.3, n_iter: int = 40):
    """λ > 1/4 seçildiğinde ne olduğunu gösterir: çözümün maksimum değeri patlar."""
    u = img.copy()
    max_abs = []
    for _ in range(n_iter):
        u = heat_step(u, lam)
        max_abs.append(float(np.max(np.abs(u))))
    return u, max_abs


def _psnr(a, b):
    e = np.mean((a - np.clip(b, 0, 1)) ** 2)
    return 10.0 * np.log10(1.0 / e)
