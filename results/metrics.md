# Sayısal Sonuçlar

_Bu dosya `run_all.py` tarafından otomatik üretilmiştir._

## 1. SVD ile sıkıştırma (camera, 512x512)

| k | Sıkıştırma oranı | Enerji (%) | PSNR (dB) | SSIM |
|---|---|---|---|---|
| 5 | 51.2x | 97.04 | 20.01 | 0.557 |
| 20 | 12.8x | 98.98 | 24.62 | 0.656 |
| 50 | 5.1x | 99.60 | 28.64 | 0.778 |
| 100 | 2.6x | 99.85 | 32.82 | 0.885 |

Enerjinin %99'u için gereken rank: **k = 21** (sıkıştırma oranı 12.2x).

## 2. Fourier filtreleme

| Görüntü | PSNR (dB) | SSIM |
|---|---|---|
| Periyodik gürültülü | 15.72 | 0.175 |
| Gauss alçak geçiren (D₀=20) | 22.05 | 0.578 |
| Çentik (notch) filtresi | 29.52 | 0.808 |

Spektrumda otomatik bulunan gürültü tepeleri (satır, sütun): [(231, 216), (281, 296)]

## 3. KDD ile gürültü azaltma (camera + Gauss gürültüsü σ=0.08)

| Yöntem | En iyi adım sayısı | PSNR (dB) | SSIM |
|---|---|---|---|
| Gürültülü | – | 22.24 | 0.361 |
| Isı denklemi (λ=0.25) | 2 | 26.96 | 0.604 |
| Perona–Malik (K=0.08, λ=0.2) | 8 | 29.25 | 0.759 |

Kararsızlık deneyi: λ=0.30 ile 40 adım sonra max|u| = 1.83e+04 (λ=0.25 ile 0.90).

## 4. Bulanık mantık ile kontrast iyileştirme (moon)

| Yöntem | RMS kontrast | Entropi (bit) | Kullanılan gri aralık |
|---|---|---|---|
| Orijinal | 0.052 | 4.88 | 0.23 – 0.55 |
| Doğrusal germe | 0.122 | 4.78 | 0.00 – 1.00 |
| Histogram eşitleme | 0.290 | 4.72 | 0.01 – 0.99 |
| Bulanık mantık | 0.120 | 4.78 | 0.00 – 1.00 |

Üyelik parametreleri: alt=0.227, medyan=0.443, üst=0.553
