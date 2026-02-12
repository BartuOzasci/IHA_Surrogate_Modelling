"""
utils.py
Görselleştirme, raporlama ve yardımcı fonksiyonlar.

Optimizasyon sürecini anlamak için 4 tip grafik üretir:
  1. Yakınsama grafiği — iterasyonlara göre en iyi amaç değeri.
  2. Tasarım parametreleri evrimi — L, w, t'nin iterasyon boyunca değişimi.
  3. Keşif vs sömürü haritası — ziyaret edilen noktaların (L, t) uzayındaki dağılımı.
  4. Fiziksel sonuç dağılımı — kütle vs sehim, kısıt sınırı ile birlikte.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_DIR, PLOT_DPI, DEFLECTION_LIMIT


def plot_convergence(
    history_y: np.ndarray,
    title: str = "Bayesian Optimizasyon Yakınsama Grafiği",
) -> None:
    """
    İterasyonlara göre en iyi (kümülatif minimum) amaç değerinin değişimini çizer.
    Optimizasyonun ne kadar hızlı yakınsadığını gösterir.

    Args:
        history_y: Tüm amaç değerleri dizisi (n_total,).
        title: Grafik başlığı.
    """
    cumulative_best = np.minimum.accumulate(history_y)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, len(history_y) + 1), history_y, "o--",
            alpha=0.4, markersize=4, label="Amaç Değeri")
    ax.plot(range(1, len(cumulative_best) + 1), cumulative_best, "r-",
            linewidth=2.5, label="En İyi (Kümülatif Min)")
    ax.axhline(y=cumulative_best[-1], color="green", ls=":", alpha=0.6,
               label=f"Son En İyi = {cumulative_best[-1]:.4f} kg")
    ax.set_xlabel("Değerlendirme Sayısı", fontsize=12)
    ax.set_ylabel("Amaç Fonksiyonu (kg veya ceza)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = RESULTS_DIR / "yakinlasma.png"
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    print(f"  Grafik kaydedildi → {path}")
    plt.close()


def plot_design_evolution(history_X: np.ndarray) -> None:
    """
    Tasarım parametrelerinin (L, w, t) iterasyonlar boyunca değişimini çizer.
    Optimizasyonun parametreleri nasıl ayarladığını gösterir.

    Args:
        history_X: (n_total, 3) boyutunda tüm değerlendirilen tasarımlar.
    """
    labels = ["Uzunluk — L (m)", "Genişlik — w (m)", "Kalınlık — t (m)"]
    colors = ["#2196F3", "#FF9800", "#4CAF50"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    iterations = range(1, len(history_X) + 1)

    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        ax.plot(iterations, history_X[:, i], "o-", color=color,
                markersize=3, linewidth=1.2, alpha=0.8)
        ax.set_ylabel(label, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axvline(x=15, color="gray", ls="--", alpha=0.4, label="DoE sonu" if i == 0 else "")

    axes[0].legend(fontsize=9)
    axes[0].set_title("Tasarım Parametreleri Evrimi", fontsize=14)
    axes[-1].set_xlabel("Değerlendirme Sayısı", fontsize=12)

    plt.tight_layout()
    path = RESULTS_DIR / "parametre_evrimi.png"
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    print(f"  Grafik kaydedildi → {path}")
    plt.close()


def plot_exploration_map(history_X: np.ndarray, history_y: np.ndarray) -> None:
    """
    (L, t) uzayında ziyaret edilen noktaların scatter grafiğini çizer.
    Renk = amaç değeri, boyut = kısıt durumu.

    Keşif (exploration) ve sömürü (exploitation) davranışını görselleştirir:
    - Yayılmış noktalar → keşif (model bilinmeyen bölgeleri araştırıyor)
    - Kümelenmiş noktalar → sömürü (model bilinen iyi bölgeyi ince ayarlıyor)

    Args:
        history_X: (n_total, 3) boyutunda tasarımlar.
        history_y: (n_total,) boyutunda amaç değerleri.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Geçerli ve geçersiz tasarımları ayır (ceza eşiğine göre)
    valid_mask = history_y < 1e5
    invalid_mask = ~valid_mask

    scatter = ax.scatter(
        history_X[valid_mask, 0], history_X[valid_mask, 2],
        c=history_y[valid_mask], cmap="viridis_r", s=50,
        edgecolors="k", linewidths=0.5, label="Geçerli",
    )
    if invalid_mask.any():
        ax.scatter(
            history_X[invalid_mask, 0], history_X[invalid_mask, 2],
            c="red", marker="x", s=60, linewidths=1.5, label="Geçersiz (kısıt ihlali)",
        )

    # DoE ve aktif öğrenme noktalarını farklı göster
    n_doe = min(15, len(history_X))
    ax.scatter(
        history_X[:n_doe, 0], history_X[:n_doe, 2],
        facecolors="none", edgecolors="blue", s=100, linewidths=2,
        label="İlk DoE noktaları",
    )

    plt.colorbar(scatter, label="Kütle (kg)")
    ax.set_xlabel("Kanat Uzunluğu — L (m)", fontsize=12)
    ax.set_ylabel("Kalınlık — t (m)", fontsize=12)
    ax.set_title("Keşif & Sömürü Haritası (L vs t)", fontsize=14)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = RESULTS_DIR / "kesif_haritasi.png"
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    print(f"  Grafik kaydedildi → {path}")
    plt.close()


def plot_mass_vs_deflection(
    masses: np.ndarray, deflections: np.ndarray
) -> None:
    """
    Kütle vs sehim scatter grafiğini çizer. Kısıt sınırı (δ = 5 cm)
    kırmızı dikey çizgiyle gösterilir.

    Args:
        masses: (n_total,) boyutunda kütle değerleri (kg).
        deflections: (n_total,) boyutunda sehim değerleri (m).
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    valid = deflections <= DEFLECTION_LIMIT
    invalid = ~valid

    ax.scatter(deflections[valid], masses[valid], c="green", alpha=0.7,
               edgecolors="k", linewidths=0.5, label="Geçerli (δ ≤ 5 cm)", s=50)
    if invalid.any():
        ax.scatter(deflections[invalid], masses[invalid], c="red", alpha=0.5,
                   marker="x", s=50, label="Geçersiz (δ > 5 cm)")

    ax.axvline(x=DEFLECTION_LIMIT, color="red", ls="--", lw=2,
               label=f"Kısıt Sınırı (δ = {DEFLECTION_LIMIT} m)")

    ax.set_xlabel("Sehim — δ (m)", fontsize=12)
    ax.set_ylabel("Kütle — m (kg)", fontsize=12)
    ax.set_title("Kütle vs Sehim Dağılımı", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = RESULTS_DIR / "kutle_sehim.png"
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    print(f"  Grafik kaydedildi → {path}")
    plt.close()


def print_iteration_summary(
    iteration: int,
    x: np.ndarray,
    obj: float,
    mass: float,
    defl: float,
    ei: float,
    is_valid: bool,
) -> None:
    """
    Her aktif öğrenme iterasyonunun özetini konsola yazdırır.

    Args:
        iteration: İterasyon numarası.
        x: Değerlendirilen tasarım noktası [L, w, t].
        obj: Cezalandırılmış amaç değeri.
        mass: Kütle (kg).
        defl: Sehim (m).
        ei: Expected Improvement değeri.
        is_valid: Kısıt sağlanıyor mu.
    """
    status = "✓ GEÇERLİ" if is_valid else "✗ GEÇERSİZ"
    print(
        f"  [{iteration:>2d}] L={x[0]:.4f}  w={x[1]:.4f}  t={x[2]:.5f}  |  "
        f"Kütle={mass:.4f} kg  δ={defl:.5f} m  {status}  |  EI={ei:.6f}"
    )


def print_final_report(
    best_x: np.ndarray,
    best_mass: float,
    best_defl: float,
    n_total: int,
    n_valid: int,
) -> None:
    """
    Optimizasyon sonuç raporunu biçimli olarak yazdırır.

    Args:
        best_x: En iyi tasarım parametreleri [L, w, t].
        best_mass: En iyi kütlenin değeri (kg).
        best_defl: En iyi tasarımın sehimi (m).
        n_total: Toplam değerlendirme sayısı.
        n_valid: Geçerli tasarım sayısı.
    """
    print("\n" + "=" * 60)
    print("  OPTİMİZASYON SONUÇ RAPORU")
    print("=" * 60)
    print(f"  Toplam Değerlendirme:    {n_total}")
    print(f"  Geçerli Tasarımlar:      {n_valid} / {n_total}")
    print(f"  ─────────────────────────────────────")
    print(f"  EN İYİ TASARIM:")
    print(f"    Uzunluk (L):           {best_x[0]:.5f} m")
    print(f"    Genişlik (w):          {best_x[1]:.5f} m")
    print(f"    Kalınlık (t):          {best_x[2]:.6f} m")
    print(f"    Kütle:                 {best_mass:.5f} kg")
    print(f"    Sehim (δ):             {best_defl:.6f} m")
    print(f"    Kısıt Durumu:          {'GEÇERLİ ✓' if best_defl <= DEFLECTION_LIMIT else 'GEÇERSİZ ✗'}")
    print(f"    Güvenlik Payı:         {((DEFLECTION_LIMIT - best_defl) / DEFLECTION_LIMIT * 100):.1f}%")
    print("=" * 60)
