"""
main.py
İHA kanat yapısal optimizasyonu için Bayesian Optimizasyon aktif öğrenme döngüsü.

Çalışma Akışı:
  1. Warm Start kontrolü — kayıtlı model ve geçmiş varsa yükle.
  2. İlk Deney Tasarımı (DoE) — LHS ile başlangıç noktaları üret.
  3. Maliyetli simülasyonla başlangıç verilerini topla.
  4. Surrogate (GP) modelini eğit.
  5. Aktif Öğrenme Döngüsü:
     a. Expected Improvement (EI) ile sonraki aday noktayı bul.
     b. Maliyetli simülasyonu bu noktada çalıştır.
     c. Veriyi genişlet, modeli yeniden eğit.
     d. En iyi sonucu güncelle.
  6. Sonuçları raporla ve grafikleri oluştur.
"""
import time
import numpy as np
import joblib

from config import (
    N_INITIAL_SAMPLES,
    N_ITERATIONS,
    DEFLECTION_LIMIT,
    PLOT_ENABLED,
    HISTORY_PATH,
)
from physics import WingSimulator
from surrogate import SurrogateModel
from optimizer import (
    propose_next_sample,
    generate_initial_doe,
    expected_improvement,
)
from utils import (
    plot_convergence,
    plot_design_evolution,
    plot_exploration_map,
    plot_mass_vs_deflection,
    print_iteration_summary,
    print_final_report,
)


def main() -> None:
    """
    Bayesian Optimizasyon ile İHA kanat tasarımı ana akışı.

    Hedef: Kütleyi minimize et, sehim kısıtını (δ < 5 cm) sağla.
    Yöntem: Gaussian Process + Expected Improvement aktif öğrenme.
    """
    print("=" * 60)
    print("  İHA KANAT YAPISAL OPTİMİZASYONU")
    print("  Bayesian Optimizasyon + Aktif Öğrenme")
    print("=" * 60)

    surrogate = SurrogateModel()

    # Değerlendirme geçmişi
    history_X: np.ndarray   # Tüm tasarım parametreleri
    history_y: np.ndarray   # Tüm cezalandırılmış amaç değerleri
    history_mass: np.ndarray
    history_defl: np.ndarray

    # ─── 1. Warm Start Kontrolü ─────────────────────────────
    loaded = False
    if surrogate.load():
        try:
            data = joblib.load(HISTORY_PATH)
            history_X = data["X"]
            history_y = data["y"]
            history_mass = data["mass"]
            history_defl = data["defl"]
            loaded = True
            print(f"  Geçmiş yüklendi → {len(history_X)} değerlendirme.")
        except Exception:
            print("  [Uyarı] Optimizasyon geçmişi yüklenemedi, sıfırdan başlanıyor.")
            loaded = False

    if not loaded:
        # ─── 2. İlk Deney Tasarımı (DoE) ────────────────────
        print("\n" + "─" * 60)
        print("  AŞAMA 1: İlk Deney Tasarımı (DoE)")
        print("─" * 60)

        print(f"\n  {N_INITIAL_SAMPLES} başlangıç noktası üretiliyor (LHS)...")
        X_doe = generate_initial_doe(N_INITIAL_SAMPLES)

        # ─── 3. Maliyetli Simülasyon ────────────────────────
        print(f"  Fizik simülatörü çalıştırılıyor ({N_INITIAL_SAMPLES} çağrı)...\n")
        t0 = time.time()

        doe_y = []
        doe_mass = []
        doe_defl = []

        for i, x in enumerate(X_doe):
            mass_val, defl_val = WingSimulator.simulate(x, delay=True)
            obj_val = WingSimulator.penalized_objective(x, delay=False)
            is_valid = defl_val <= DEFLECTION_LIMIT

            doe_y.append(obj_val)
            doe_mass.append(mass_val)
            doe_defl.append(defl_val)

            status = "✓" if is_valid else "✗"
            print(f"  DoE [{i+1:>2d}/{N_INITIAL_SAMPLES}] "
                  f"L={x[0]:.3f}  w={x[1]:.3f}  t={x[2]:.4f}  |  "
                  f"Kütle={mass_val:.4f} kg  δ={defl_val:.4f} m  {status}")

        elapsed = time.time() - t0
        print(f"\n  DoE tamamlandı ({elapsed:.1f}s)")

        history_X = X_doe
        history_y = np.array(doe_y)
        history_mass = np.array(doe_mass)
        history_defl = np.array(doe_defl)

        # ─── 4. İlk GP Eğitimi ──────────────────────────────
        print()
        surrogate.fit(history_X, history_y)

    # ─── 5. Aktif Öğrenme Döngüsü ───────────────────────────
    print("\n" + "─" * 60)
    print("  AŞAMA 2: Aktif Öğrenme Döngüsü (Bayesian Optimizasyon)")
    print("─" * 60)
    print(f"  İterasyon sayısı: {N_ITERATIONS}")
    print(f"  Kısıt: Sehim (δ) < {DEFLECTION_LIMIT} m")
    print()

    for iteration in range(1, N_ITERATIONS + 1):
        # A. Mevcut en iyi değeri belirle
        f_best = np.min(history_y)

        # B. Expected Improvement ile sonraki aday noktayı bul
        x_next, ei_value = propose_next_sample(surrogate, f_best)

        # C. Maliyetli simülasyonu çalıştır
        mass_val, defl_val = WingSimulator.simulate(x_next[0], delay=True)
        obj_val = WingSimulator.penalized_objective(x_next[0], delay=False)
        is_valid = defl_val <= DEFLECTION_LIMIT

        # D. Geçmişi güncelle
        history_X = np.vstack([history_X, x_next])
        history_y = np.append(history_y, obj_val)
        history_mass = np.append(history_mass, mass_val)
        history_defl = np.append(history_defl, defl_val)

        # E. İterasyon özetini yazdır
        print_iteration_summary(
            iteration, x_next[0], obj_val, mass_val, defl_val, ei_value, is_valid
        )

        # F. Surrogate'i güncel veriyle yeniden eğit
        surrogate.fit(history_X, history_y)

    # ─── 6. Sonuçları Kaydet ─────────────────────────────────
    print("\n" + "─" * 60)
    print("  AŞAMA 3: Sonuçlar & Raporlama")
    print("─" * 60)

    # Modeli ve geçmişi kaydet (Warm Start için)
    surrogate.save()
    joblib.dump({
        "X": history_X,
        "y": history_y,
        "mass": history_mass,
        "defl": history_defl,
    }, HISTORY_PATH)
    print(f"  Optimizasyon geçmişi kaydedildi → {HISTORY_PATH}")

    # ─── En İyi Geçerli Tasarımı Bul ────────────────────────
    valid_mask = history_defl <= DEFLECTION_LIMIT
    n_valid = int(np.sum(valid_mask))

    if n_valid > 0:
        # Geçerli tasarımlar arasında en düşük kütleyi bul
        valid_indices = np.where(valid_mask)[0]
        best_valid_idx = valid_indices[np.argmin(history_mass[valid_indices])]

        best_x = history_X[best_valid_idx]
        best_mass = history_mass[best_valid_idx]
        best_defl = history_defl[best_valid_idx]
    else:
        # Hiç geçerli tasarım yoksa en düşük cezalı olanı göster
        best_idx = np.argmin(history_y)
        best_x = history_X[best_idx]
        best_mass = history_mass[best_idx]
        best_defl = history_defl[best_idx]
        print("\n  [UYARI] Hiçbir geçerli tasarım bulunamadı! Daha fazla iterasyon deneyin.")

    print_final_report(
        best_x, best_mass, best_defl, len(history_y), n_valid
    )

    # ─── 7. Görselleştirme ───────────────────────────────────
    if PLOT_ENABLED:
        print("\n  Grafikler oluşturuluyor...")
        plot_convergence(history_y)
        plot_design_evolution(history_X)
        plot_exploration_map(history_X, history_y)
        plot_mass_vs_deflection(history_mass, history_defl)
        print("  Tüm grafikler results/ klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
