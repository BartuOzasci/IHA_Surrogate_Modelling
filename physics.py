"""
physics.py
İHA kanadının yapısal davranışını simüle eden kara kutu fizik motoru.

Euler–Bernoulli konsol kiriş teorisine dayanır:
  - Serbest uca uygulanan nokta yük altında sehim hesaplanır.
  - Kanat kütlesi geometri ve malzeme yoğunluğundan türetilir.

Her fonksiyon çağrısı yapay gecikme içerir ve gerçek bir yüksek
doğruluklu CAE/FEA çözücüsünün hesaplama maliyetini taklit eder.
"""
import time
import numpy as np
from typing import Tuple

from config import (
    LOAD_FORCE,
    YOUNG_MODULUS,
    DENSITY,
    DEFLECTION_LIMIT,
    PENALTY_VALUE,
    SIMULATION_DELAY,
)


class WingSimulator:
    """
    İHA kanat simülatörü — hesaplama açısından maliyetli "kara kutu".

    Euler–Bernoulli kiriş formülleri:
        Atalet Momenti:  I = (w · t³) / 12
        Sehim (δ):       δ = (F · L³) / (3 · E · I)
        Kütle:           m = L · w · t · ρ

    Burada:
        L = kanat uzunluğu (m)
        w = kord genişliği (m)
        t = malzeme kalınlığı (m)
        F = uygulanan kuvvet (N)
        E = Young modülü (Pa)
        ρ = malzeme yoğunluğu (kg/m³)
    """

    # ─── Fizik Hesaplamaları ────────────────────────────────

    @staticmethod
    def moment_of_inertia(w: float, t: float) -> float:
        """
        Dikdörtgen kesitin alan atalet momentini hesaplar.

        Formül: I = (w · t³) / 12

        Args:
            w: Kord genişliği (m).
            t: Malzeme kalınlığı (m).

        Returns:
            Atalet momenti (m⁴).
        """
        return (w * t ** 3) / 12.0

    @staticmethod
    def deflection(L: float, w: float, t: float) -> float:
        """
        Konsol kirişin serbest ucundaki sehimi hesaplar.

        Formül: δ = (F · L³) / (3 · E · I)

        Args:
            L: Kanat uzunluğu (m).
            w: Kord genişliği (m).
            t: Malzeme kalınlığı (m).

        Returns:
            Sehim değeri (m).
        """
        I = WingSimulator.moment_of_inertia(w, t)
        if I < 1e-30:
            return float("inf")
        return (LOAD_FORCE * L ** 3) / (3.0 * YOUNG_MODULUS * I)

    @staticmethod
    def mass(L: float, w: float, t: float) -> float:
        """
        Kanat kütlesini hesaplar (dikdörtgen kesit varsayımıyla).

        Formül: m = L · w · t · ρ

        Args:
            L: Kanat uzunluğu (m).
            w: Kord genişliği (m).
            t: Malzeme kalınlığı (m).

        Returns:
            Kütle (kg).
        """
        return L * w * t * DENSITY

    # ─── Simülasyon Arayüzü ────────────────────────────────

    @staticmethod
    def simulate(x: np.ndarray, delay: bool = True) -> Tuple[float, float]:
        """
        Verilen tasarım parametreleri için kütleyi ve sehimi hesaplar.

        Args:
            x: [L, w, t] şeklinde 1B tasarım parametreleri dizisi.
            delay: True ise yapay gecikme uygular (maliyet simülasyonu).

        Returns:
            (kütle, sehim) demeti — (kg, m).
        """
        if delay:
            time.sleep(SIMULATION_DELAY)

        L, w, t = float(x[0]), float(x[1]), float(x[2])
        m = WingSimulator.mass(L, w, t)
        d = WingSimulator.deflection(L, w, t)
        return m, d

    @staticmethod
    def penalized_objective(x: np.ndarray, delay: bool = True) -> float:
        """
        Cezalandırılmış amaç fonksiyonu — Bayesian optimizasyon tarafından
        minimize edilen değeri döndürür.

        Strateji:
          - Sehim kısıtı sağlanıyorsa (δ ≤ limit) → pozitif kütle döner.
          - Kısıt ihlal ediliyorsa (δ > limit) → büyük ceza değeri döner.

        Amaç: Kütleyi MİNİMİZE etmek, bu yüzden doğrudan kütle (veya ceza)
        döndürülür. Surrogate bu değeri öğrenir ve Expected Improvement
        en düşük değerli bölgeye yönelir.

        Args:
            x: [L, w, t] şeklinde tasarım parametreleri.
            delay: Yapay gecikme uygulansın mı.

        Returns:
            Cezalandırılmış amaç fonksiyonu değeri.
        """
        m, d = WingSimulator.simulate(x, delay=delay)

        if d <= DEFLECTION_LIMIT:
            return m  # GEÇERLİ tasarım — kütle döner (minimize edilecek)
        else:
            # GEÇERSİZ tasarım — ceza + kısıt ihlal miktarı
            violation = d - DEFLECTION_LIMIT
            return PENALTY_VALUE + violation * 1e4

    @staticmethod
    def simulate_batch(
        X: np.ndarray, delay: bool = False, verbose: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bir grup tasarım parametresi için toplu simülasyon yapar.

        Args:
            X: (n_samples, 3) boyutunda tasarım matrisi.
            delay: Yapay gecikme uygulansın mı.
            verbose: İlerleme durumu yazdırılsın mı.

        Returns:
            (kütleler, sehimler) — her biri (n_samples,) boyutunda.
        """
        masses, deflections = [], []
        n = len(X)
        for i, x in enumerate(X):
            if verbose and (i + 1) % max(1, n // 5) == 0:
                print(f"    > Simülasyon {i + 1}/{n}...")
            m, d = WingSimulator.simulate(x, delay=delay)
            masses.append(m)
            deflections.append(d)
        return np.array(masses), np.array(deflections)

    @staticmethod
    def penalized_batch(X: np.ndarray, delay: bool = False) -> np.ndarray:
        """
        Toplu cezalandırılmış amaç fonksiyonu değerlendirmesi.

        Args:
            X: (n_samples, 3) boyutunda tasarım matrisi.
            delay: Yapay gecikme uygulansın mı.

        Returns:
            (n_samples,) boyutunda cezalandırılmış amaç değerleri.
        """
        return np.array([
            WingSimulator.penalized_objective(x, delay=delay) for x in X
        ])
