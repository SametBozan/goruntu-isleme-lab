# Matematiksel Görüntü İşleme Laboratuvarı

Bir görüntü aslında sayılardan oluşan bir matristir. Bu projede aynı görüntüye **dört farklı matematiksel yöntem** uygulayıp sonuçları sayısal metriklerle (PSNR, SSIM, kontrast, entropi) karşılaştırıyorum. Yöntemler hazır görüntü işleme fonksiyonları yerine **numpy ile sıfırdan uygulandı**; scikit-image yalnızca test görüntüleri ve SSIM hesabı için kullanıldı.

| Modül | Yöntem | İlgili ders |
|---|---|---|
| `svd_compression.py` | Tekil değer ayrışımı ile düşük rank sıkıştırma | Lineer Cebir |
| `fourier_filter.py` | 2B FFT, alçak/yüksek geçiren ve çentik (notch) filtreleri | Fourier Analizi |
| `heat_equation.py` | Isı denklemi ve Perona–Malik ile gürültü azaltma, kararlılık analizi | KDD, Nümerik Analiz |
| `fuzzy_contrast.py` | Bulanık kural tabanlı kontrast iyileştirme | Bulanık Mantık |

## Çalıştırma

```bash
pip install -r requirements.txt
python run_all.py        # ~10 saniye, grafikler results/ klasörüne yazılır
```

## Sonuçlar

### 1. SVD ile sıkıştırma
`A_k = Σ σᵢ uᵢ vᵢᵀ` (ilk k terim). Eckart–Young teoremine göre bu, rank-k matrisler arasında en iyi yaklaşımdır.

| k | Sıkıştırma | PSNR |
|---|---|---|
| 20 | 12.8x | 24.6 dB |
| 50 | 5.1x | 28.6 dB |
| 100 | 2.6x | 32.8 dB |

Enerjinin %99'u yalnızca ilk 21 tekil değerde toplanıyor. ![svd](results/1_svd_sikistirma.png)

### 2. Fourier filtreleme
Periyodik (çizgili) gürültü spektrumda iki parlak nokta olarak görünür. Bu noktalar otomatik bulunup çentik filtresiyle silindi.
Sıradan bulanıklaştırma PSNR 22.0 dB verirken çentik filtresi **29.5 dB** verdi ve görüntü keskin kaldı. İdeal alçak geçirenin yaptığı halka (ringing) etkisi Gauss filtresinde yok. ![fourier](results/2_fourier_periyodik_gurultu.png)

### 3. KDD ile gürültü azaltma
Açık sonlu farklar şeması, Neumann sınır koşulu.

| Yöntem | PSNR | SSIM |
|---|---|---|
| Gürültülü (σ=0.08) | 22.2 dB | 0.361 |
| Isı denklemi | 27.0 dB | 0.604 |
| Perona–Malik | **29.3 dB** | **0.759** |

Kararlılık deneyi: λ ≤ 1/4 koşulu ihlal edilince (λ=0.30) çözüm 40 adımda ~10⁴ mertebesine patlıyor. ![kdd](results/3_kdd_gurultu_azaltma.png)

### 4. Bulanık mantık ile kontrast iyileştirme
Karanlık / gri / parlak üyelik fonksiyonları görüntünün yüzdeliklerinden uyarlanıyor, 3 kural ve ağırlıklı ortalama ile durulaştırılıyor.

| Yöntem | RMS kontrast |
|---|---|
| Orijinal | 0.052 |
| Doğrusal germe | 0.122 |
| Bulanık mantık | 0.120 |
| Histogram eşitleme | 0.290 |

**Dürüst yorum:** Bu basit 3 kurallı sistem sonuç olarak doğrusal germeye çok yakın çıktı; yeni bir şey kazandırmıyor. Histogram eşitleme kontrastı en çok artırıyor ama ay yüzeyinde yapay, aşırı sert bir görüntü üretiyor. Bulanık sistemin avantajı, çıkış değerlerini (`v_dark`, `v_bright`) ve kural sayısını ayarlayarak dönüşüm eğrisini serbestçe şekillendirebilmek. ![fuzzy](results/4_bulanik_kontrast.png)

## Sınırlamalar
- Tek bir test görüntüsü (camera/moon) kullanıldı, bu yüzden metrikler genel bir kıyas değil, gösterimdir.
- Isı denklemi sonucunda en iyi PSNR yalnızca 2 adımda geliyor, yani yöntem gürültüyü azaltmaktan çok yumuşatıyor. Perona–Malik belirgin şekilde daha iyi.
- Bulanık mantık modülü yalnızca gri seviye girişli ve 3 kurallı bir başlangıç sürümü.

## Geliştirilebilir
Renkli görüntüler, yerel (adaptif) bulanık kontrast, Gauss yerine tuz-biber gürültüsü, ısı denkleminde kapalı (implicit) şema.
