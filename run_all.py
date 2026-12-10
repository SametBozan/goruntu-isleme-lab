"""
Tüm deneyleri çalıştırır, grafikleri results/ klasörüne kaydeder
ve sayısal sonuçları results/metrics.md dosyasına yazar.

Kullanım:
    python run_all.py
"""

import os
import time

import matplotlib
matplotlib.use("Agg")  # ekran açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np

from lab import utils, svd_compression as svd, fourier_filter as ff
from lab import heat_equation as he, fuzzy_contrast as fz

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 140, "font.size": 10,
    "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GREEN, RED, GRAY = "#2b6cb0", "#dd6b20", "#2f855a", "#c53030", "#718096"

report = ["# Sayısal Sonuçlar\n", "_Bu dosya `run_all.py` tarafından otomatik üretilmiştir._\n"]


def show(ax, img, title, cmap="gray", vmin=0, vmax=1):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print(f"  kaydedildi: results/{name}")


# =====================================================================
# 1) SVD ile sıkıştırma
# =====================================================================
def run_svd():
    print("[1/4] SVD ile sıkıştırma")
    img = utils.load_image("camera")
    m, n = img.shape
    U, s, Vt = svd.svd_decompose(img)

    ks = [5, 20, 50, 100]
    fig, axes = plt.subplots(1, len(ks) + 1, figsize=(16, 3.8))
    show(axes[0], img, f"Orijinal ({m}x{n})")
    rows = []
    for ax, k in zip(axes[1:], ks):
        rec = svd.reconstruct(U, s, Vt, k)
        p, q = utils.psnr(img, rec), utils.ssim(img, rec)
        cr = svd.compression_ratio(m, n, k)
        en = svd.energy_captured(s, k)
        rows.append((k, cr, en, p, q))
        show(ax, rec, f"k = {k}\nPSNR {p:.1f} dB · {cr:.1f}x küçük")
    save(fig, "1_svd_sikistirma.png")

    # Eğriler
    k_all = np.arange(1, 201)
    psnrs = [utils.psnr(img, svd.reconstruct(U, s, Vt, k)) for k in k_all]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.semilogy(np.arange(1, len(s) + 1), s, color=BLUE)
    a1.set_xlabel("i"); a1.set_ylabel("σᵢ (log ölçek)")
    a1.set_title("Tekil değerler hızla küçülüyor → az sayıda bileşen yeterli")
    a2.plot(k_all, psnrs, color=BLUE, label="PSNR (dB)")
    a2.set_xlabel("Kullanılan tekil değer sayısı k"); a2.set_ylabel("PSNR (dB)", color=BLUE)
    a2b = a2.twinx()
    a2b.plot(k_all, [svd.compression_ratio(m, n, k) for k in k_all], color=ORANGE)
    a2b.set_ylabel("Sıkıştırma oranı (x)", color=ORANGE); a2b.set_yscale("log")
    a2b.spines["right"].set_visible(True)
    a2.set_title("Kalite ↔ boyut dengesi")
    save(fig, "1_svd_egriler.png")

    k99 = svd.rank_for_energy(s, 0.99)
    report.append("## 1. SVD ile sıkıştırma (camera, 512x512)\n")
    report.append("| k | Sıkıştırma oranı | Enerji (%) | PSNR (dB) | SSIM |")
    report.append("|---|---|---|---|---|")
    for k, cr, en, p, q in rows:
        report.append(f"| {k} | {cr:.1f}x | {100*en:.2f} | {p:.2f} | {q:.3f} |")
    report.append(f"\nEnerjinin %99'u için gereken rank: **k = {k99}** "
                  f"(sıkıştırma oranı {svd.compression_ratio(m, n, k99):.1f}x).\n")


# =====================================================================
# 2) Fourier filtreleme
# =====================================================================
def run_fourier():
    print("[2/4] Fourier filtreleme")
    img = utils.load_image("camera")
    sh = img.shape
    cutoff = 30

    ideal = ff.apply_filter(img, ff.ideal_lowpass(sh, cutoff))
    gauss = ff.apply_filter(img, ff.gaussian_lowpass(sh, cutoff))
    high = ff.apply_filter(img, ff.gaussian_highpass(sh, 15))

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.9))
    show(axes[0], img, "Orijinal")
    sp = ff.spectrum(img)
    show(axes[1], sp, "Genlik spektrumu (log)", cmap="magma", vmin=sp.min(), vmax=sp.max())
    show(axes[2], np.clip(ideal, 0, 1), f"İdeal alçak geçiren (D₀={cutoff})\nhalka (ringing) etkisi")
    show(axes[3], np.clip(gauss, 0, 1), f"Gauss alçak geçiren (D₀={cutoff})\nyumuşak, halkasız")
    hn = (high - high.min()) / (high.max() - high.min())
    show(axes[4], hn, "Gauss yüksek geçiren\n→ kenarlar")
    save(fig, "2_fourier_filtreler.png")

    # Periyodik gürültü temizleme
    noisy = utils.add_periodic_noise(img)
    peaks = [(int(r), int(c)) for r, c in ff.find_periodic_peaks(noisy, n_peaks=2)]
    H = ff.notch_filter(sh, peaks, radius=6)
    clean = np.clip(ff.apply_filter(noisy, H), 0, 1)
    # Karşılaştırma: aynı görüntüye sıradan Gauss alçak geçiren
    blur = np.clip(ff.apply_filter(noisy, ff.gaussian_lowpass(sh, 20)), 0, 1)

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.9))
    show(axes[0], noisy, f"Periyodik gürültülü\nPSNR {utils.psnr(img, noisy):.1f} dB")
    spn = ff.spectrum(noisy)
    show(axes[1], spn, "Spektrum: gürültü = 2 parlak nokta", cmap="magma",
         vmin=spn.min(), vmax=spn.max())
    for r, c in peaks:
        axes[1].add_patch(plt.Circle((c, r), 12, fill=False, color="cyan", lw=1.5))
    show(axes[2], H, "Çentik (notch) maskesi")
    show(axes[3], blur, f"Sıradan bulanıklaştırma\nPSNR {utils.psnr(img, blur):.1f} dB")
    show(axes[4], clean, f"Çentik filtresi sonrası\nPSNR {utils.psnr(img, clean):.1f} dB")
    save(fig, "2_fourier_periyodik_gurultu.png")

    report.append("## 2. Fourier filtreleme\n")
    report.append("| Görüntü | PSNR (dB) | SSIM |")
    report.append("|---|---|---|")
    for name, im in [("Periyodik gürültülü", noisy), ("Gauss alçak geçiren (D₀=20)", blur),
                     ("Çentik (notch) filtresi", clean)]:
        report.append(f"| {name} | {utils.psnr(img, im):.2f} | {utils.ssim(img, im):.3f} |")
    report.append(f"\nSpektrumda otomatik bulunan gürültü tepeleri (satır, sütun): {peaks}\n")


# =====================================================================
# 3) Isı denklemi ve Perona-Malik
# =====================================================================
def run_heat():
    print("[3/4] KDD ile gürültü azaltma")
    img = utils.load_image("camera")
    noisy = utils.add_gaussian_noise(img, sigma=0.08)
    N = 60

    _, h_heat = he.heat_diffusion(noisy, N, lam=0.25, reference=img)
    _, h_pm = he.perona_malik(noisy, N, K=0.08, lam=0.2, reference=img)
    best_heat, best_pm = int(np.argmax(h_heat)) + 1, int(np.argmax(h_pm)) + 1
    u_heat, _ = he.heat_diffusion(noisy, best_heat, lam=0.25)
    u_pm, _ = he.perona_malik(noisy, best_pm, K=0.08, lam=0.2)
    u_heat, u_pm = np.clip(u_heat, 0, 1), np.clip(u_pm, 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    show(axes[0], img, "Temiz")
    show(axes[1], noisy, f"Gauss gürültülü (σ=0.08)\nPSNR {utils.psnr(img, noisy):.1f} dB")
    show(axes[2], u_heat, f"Isı denklemi ({best_heat} adım)\nPSNR {utils.psnr(img, u_heat):.1f} dB")
    show(axes[3], u_pm, f"Perona–Malik ({best_pm} adım)\nPSNR {utils.psnr(img, u_pm):.1f} dB")
    save(fig, "3_kdd_gurultu_azaltma.png")

    # Yakınlaştırılmış karşılaştırma (kenar korunması görünsün)
    sl = (slice(80, 240), slice(180, 340))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    show(axes[0], noisy[sl], "Gürültülü (yakın plan)")
    show(axes[1], u_heat[sl], "Isı denklemi: kenarlar da bulanık")
    show(axes[2], u_pm[sl], "Perona–Malik: kenarlar korunuyor")
    save(fig, "3_kdd_yakin_plan.png")

    # PSNR - iterasyon eğrisi + kararsızlık
    _, blow = he.instability_demo(noisy, lam=0.30, n_iter=40)
    _, stable = he.instability_demo(noisy, lam=0.25, n_iter=40)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    it = np.arange(1, N + 1)
    a1.plot(it, h_heat, color=BLUE, label="Isı denklemi")
    a1.plot(it, h_pm, color=ORANGE, label="Perona–Malik")
    a1.axhline(utils.psnr(img, noisy), color=GRAY, ls="--", lw=1, label="Gürültülü başlangıç")
    a1.scatter([best_heat, best_pm], [h_heat[best_heat - 1], h_pm[best_pm - 1]],
               color=[BLUE, ORANGE], zorder=3)
    a1.set_xlabel("İterasyon"); a1.set_ylabel("PSNR (dB)")
    a1.set_title("Çok az: gürültü kalır · Çok fazla: görüntü bulanıklaşır")
    a1.legend(frameon=False)
    a2.semilogy(np.arange(1, 41), stable, color=GREEN, label="λ = 0.25 (kararlı)")
    a2.semilogy(np.arange(1, 41), blow, color=RED, label="λ = 0.30 (kararsız)")
    a2.set_xlabel("İterasyon"); a2.set_ylabel("max |u| (log ölçek)")
    a2.set_title("Kararlılık koşulu λ ≤ 1/4 ihlal edilince çözüm patlıyor")
    a2.legend(frameon=False)
    save(fig, "3_kdd_egriler.png")

    report.append("## 3. KDD ile gürültü azaltma (camera + Gauss gürültüsü σ=0.08)\n")
    report.append("| Yöntem | En iyi adım sayısı | PSNR (dB) | SSIM |")
    report.append("|---|---|---|---|")
    report.append(f"| Gürültülü | – | {utils.psnr(img, noisy):.2f} | {utils.ssim(img, noisy):.3f} |")
    report.append(f"| Isı denklemi (λ=0.25) | {best_heat} | {utils.psnr(img, u_heat):.2f} | {utils.ssim(img, u_heat):.3f} |")
    report.append(f"| Perona–Malik (K=0.08, λ=0.2) | {best_pm} | {utils.psnr(img, u_pm):.2f} | {utils.ssim(img, u_pm):.3f} |")
    report.append(f"\nKararsızlık deneyi: λ=0.30 ile 40 adım sonra max|u| = {blow[-1]:.2e} "
                  f"(λ=0.25 ile {stable[-1]:.2f}).\n")


# =====================================================================
# 4) Bulanık mantık ile kontrast iyileştirme
# =====================================================================
def run_fuzzy():
    print("[4/4] Bulanık mantık ile kontrast iyileştirme")
    img = utils.load_image("moon")  # doğal olarak düşük kontrastlı bir görüntü

    ls_ = fz.linear_stretch(img)
    he_ = fz.histogram_equalization(img)
    fu_, params = fz.fuzzy_enhance(img)

    results = [("Orijinal", img), ("Doğrusal germe", ls_),
               ("Histogram eşitleme", he_), ("Bulanık mantık", fu_)]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7), gridspec_kw={"height_ratios": [3, 1.2]})
    for j, (name, im) in enumerate(results):
        show(axes[0, j], im, f"{name}\nkontrast {utils.rms_contrast(im):.3f} · "
                             f"entropi {utils.entropy(im):.2f} bit")
        axes[1, j].hist(im.ravel(), bins=128, range=(0, 1), color=BLUE)
        axes[1, j].set_yticks([]); axes[1, j].set_xlim(0, 1)
        axes[1, j].set_xlabel("gri seviye")
    save(fig, "4_bulanik_kontrast.png")

    x, y, (md, mg, mb) = fz.fuzzy_transfer_curve(params)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(x, md, color="#2d3748", label="μ_karanlık")
    a1.plot(x, mg, color=GRAY, label="μ_gri")
    a1.plot(x, mb, color=ORANGE, label="μ_parlak")
    for v, lab in [(params["lo"], "alt"), (params["mid"], "medyan"), (params["hi"], "üst")]:
        a1.axvline(v, color="#cbd5e0", lw=0.8, ls="--")
    a1.set_xlabel("Giriş gri seviyesi"); a1.set_ylabel("Üyelik derecesi")
    a1.set_title("Üyelik fonksiyonları (görüntüye uyarlanmış)")
    a1.legend(frameon=False)
    a2.plot(x, x, color=GRAY, ls="--", lw=1, label="değişiklik yok (y = x)")
    a2.plot(x, np.clip((x - params["lo"]) / (params["hi"] - params["lo"]), 0, 1),
            color=GREEN, label="doğrusal germe")
    a2.plot(x, y, color=BLUE, lw=2, label="bulanık sistem")
    a2.set_xlabel("Giriş"); a2.set_ylabel("Çıkış")
    a2.set_title("Giriş → çıkış dönüşüm eğrileri")
    a2.legend(frameon=False)
    save(fig, "4_bulanik_uyelik.png")

    report.append("## 4. Bulanık mantık ile kontrast iyileştirme (moon)\n")
    report.append("| Yöntem | RMS kontrast | Entropi (bit) | Kullanılan gri aralık |")
    report.append("|---|---|---|---|")
    for name, im in results:
        lo, hi = np.percentile(im, [1, 99])
        report.append(f"| {name} | {utils.rms_contrast(im):.3f} | {utils.entropy(im):.2f} | "
                      f"{lo:.2f} – {hi:.2f} |")
    report.append(f"\nÜyelik parametreleri: alt={params['lo']:.3f}, "
                  f"medyan={params['mid']:.3f}, üst={params['hi']:.3f}\n")


if __name__ == "__main__":
    t0 = time.time()
    run_svd()
    run_fourier()
    run_heat()
    run_fuzzy()
    with open(os.path.join(OUT, "metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(f"Bitti ({time.time() - t0:.1f} sn). Sonuçlar: results/")
