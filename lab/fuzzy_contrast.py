"""
Modül 4 — Bulanık mantık ile kontrast iyileştirme.   [Bulanık Mantık]

Klasik mantıkta bir piksel ya "karanlık"tır ya değildir.
Bulanık mantıkta her piksel aynı anda belirli derecelerde
"karanlık", "gri" ve "parlak" olabilir (üyelik dereceleri 0..1).

Kural tabanı (Mamdani tipi, tekil/singleton çıkışlı):
    EĞER piksel KARANLIK ise  O ZAMAN daha KARANLIK yap   (çıkış v_d)
    EĞER piksel GRİ ise       O ZAMAN GRİ bırak           (çıkış v_g)
    EĞER piksel PARLAK ise    O ZAMAN daha PARLAK yap     (çıkış v_b)

Durulaştırma (ağırlıklı ortalama / ağırlık merkezi):
    v = (μ_d · v_d + μ_g · v_g + μ_b · v_b) / (μ_d + μ_g + μ_b)

Üyelik fonksiyonları görüntünün kendi istatistiklerine göre (min, ortalama, max)
uyarlanır; bu yüzden düşük kontrastlı, dar bir aralığa sıkışmış görüntüler
tüm [0,1] aralığına yayılır.

Karşılaştırma için iki klasik yöntem de burada:
    - Doğrusal germe (linear stretch)
    - Histogram eşitleme (histogram equalization)
"""

import numpy as np


# ---------------------------------------------------------------- üyelik fonksiyonları
def mu_dark(x, lo, mid):
    """Karanlık: lo'da 1, mid'de 0, arada doğrusal azalan."""
    return np.clip((mid - x) / (mid - lo), 0.0, 1.0)


def mu_gray(x, lo, mid, hi):
    """Gri: lo ve hi'de 0, mid'de 1 olan üçgen."""
    left = (x - lo) / (mid - lo)
    right = (hi - x) / (hi - mid)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def mu_bright(x, mid, hi):
    """Parlak: mid'de 0, hi'de 1, arada doğrusal artan."""
    return np.clip((x - mid) / (hi - mid), 0.0, 1.0)


# ---------------------------------------------------------------- bulanık iyileştirme
def fuzzy_enhance(img: np.ndarray, v_dark: float = 0.0, v_gray: float = 0.5,
                  v_bright: float = 1.0, low_pct: float = 1.0, high_pct: float = 99.0):
    """Bulanık kural tabanlı kontrast iyileştirme.

    low_pct/high_pct: aykırı piksellerden etkilenmemek için min/max yerine yüzdelikler.
    Döndürür: (iyileştirilmiş görüntü, üyelik fonksiyonu parametreleri)
    """
    lo, hi = np.percentile(img, [low_pct, high_pct])
    mid = float(np.median(img))
    x = np.clip(img, lo, hi)

    md = mu_dark(x, lo, mid)
    mg = mu_gray(x, lo, mid, hi)
    mb = mu_bright(x, mid, hi)

    out = (md * v_dark + mg * v_gray + mb * v_bright) / (md + mg + mb + 1e-12)
    return np.clip(out, 0.0, 1.0), dict(lo=float(lo), mid=mid, hi=float(hi))


def fuzzy_transfer_curve(params: dict, v_dark=0.0, v_gray=0.5, v_bright=1.0, n=512):
    """Bulanık sistemin giriş->çıkış eğrisini (transfer fonksiyonu) hesaplar."""
    lo, mid, hi = params["lo"], params["mid"], params["hi"]
    x = np.linspace(0, 1, n)
    xc = np.clip(x, lo, hi)
    md, mg, mb = mu_dark(xc, lo, mid), mu_gray(xc, lo, mid, hi), mu_bright(xc, mid, hi)
    y = (md * v_dark + mg * v_gray + mb * v_bright) / (md + mg + mb + 1e-12)
    return x, y, (md, mg, mb)


# ---------------------------------------------------------------- klasik yöntemler
def linear_stretch(img: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0):
    """[p_low, p_high] aralığını doğrusal olarak [0, 1]'e gerer."""
    lo, hi = np.percentile(img, [low_pct, high_pct])
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0)


def histogram_equalization(img: np.ndarray, bins: int = 256):
    """Histogram eşitleme: kümülatif dağılım fonksiyonunu (CDF) dönüşüm olarak kullanır.

    Olasılık yorumu: X piksel değeri, F_X de CDF'i ise F_X(X) ~ Uniform(0,1).
    Yani çıkış gri seviyeleri yaklaşık düzgün dağılır.
    """
    q = np.clip((img * (bins - 1)).round().astype(int), 0, bins - 1)
    hist = np.bincount(q.ravel(), minlength=bins)
    cdf = np.cumsum(hist).astype(float)
    cdf = (cdf - cdf.min()) / (cdf.max() - cdf.min())
    return cdf[q]
