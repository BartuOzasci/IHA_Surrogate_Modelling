"""
optimizer.py
Bayesian Optimizasyon mantığı — Expected Improvement (EI) edinim fonksiyonu
ve sonraki aday tasarım noktasının seçimi.

Expected Improvement Nedir?
───────────────────────────
EI, bilinen en iyi değere göre yeni bir noktanın beklenen iyileşme miktarını
ölçer. İki rekabet eden kuvveti dengeler:

  1. **Keşif (Exploration):** Belirsizliğin (σ) yüksek olduğu bilinmeyen
     bölgeleri araştırır — model orada daha iyi bir nokta bulabilir.

  2. **Sömürü (Exploitation):** Önceden iyi sonuç veren bölgeleri (düşük μ)
     ince ayar yaparak daha da iyileştirir.

Formül (minimizasyon için):
    EI(x) = (f_best − μ(x) − ξ) · Φ(Z) + σ(x) · φ(Z)

    burada Z = (f_best − μ(x) − ξ) / σ(x)
    
    f_best = şimdiye kadarki en iyi (en düşük) amaç fonksiyonu değeri
    μ(x)   = surrogate ortalaması
    σ(x)   = surrogate standart sapması (belirsizlik)
    ξ (xi) = keşif teşvik parametresi (> 0 ise daha fazla keşif)
    Φ      = standart normal CDF
    φ      = standart normal PDF

Yüksek EI → o noktayı değerlendirmek yüksek beklenen kazanç sağlar.
"""
import numpy as np
from scipy.stats import norm
from scipy.stats import qmc
from typing import Tuple

from config import (
    DESIGN_BOUNDS,
    INPUT_DIMENSION,
    EI_XI,
    EI_N_CANDIDATES,
    RANDOM_STATE,
)
from surrogate import SurrogateModel


def expected_improvement(
    X: np.ndarray,
    surrogate: SurrogateModel,
    f_best: float,
    xi: float = EI_XI,
) -> np.ndarray:
    """
    Bir grup aday nokta için Expected Improvement (EI) değerlerini hesaplar.

    MİNİMİZASYON için formüle edilmiştir:
        EI(x) = (f_best − μ − ξ) · Φ(Z) + σ · φ(Z)

    Args:
        X: Aday noktalar (n_candidates, 3).
        surrogate: Eğitilmiş GP surrogate modeli.
        f_best: Şimdiye kadarki en iyi (en düşük) amaç değeri.
        xi: Keşif-sömürü denge parametresi (ξ).

    Returns:
        (n_candidates,) boyutunda EI değerleri dizisi.
    """
    mu, sigma = surrogate.predict(X, return_std=True)

    # σ ≈ 0 olan noktaların EI'si sıfırdır (zaten bilinen nokta)
    ei = np.zeros_like(mu)
    mask = sigma > 1e-12

    improvement = f_best - mu[mask] - xi
    Z = improvement / sigma[mask]
    ei[mask] = improvement * norm.cdf(Z) + sigma[mask] * norm.pdf(Z)

    # Negatif EI olamaz
    ei = np.maximum(ei, 0.0)
    return ei


def propose_next_sample(
    surrogate: SurrogateModel,
    f_best: float,
    n_candidates: int = EI_N_CANDIDATES,
) -> Tuple[np.ndarray, float]:
    """
    Expected Improvement'ı maksimize eden sonraki aday tasarım noktasını bulur.

    Latin Hiperkup Örnekleme (LHS) ile aday havuzu oluşturulur, tümünde
    EI hesaplanır ve en yüksek EI değerine sahip nokta seçilir.

    Args:
        surrogate: Eğitilmiş GP surrogate modeli.
        f_best: Şimdiye kadarki en iyi amaç değeri.
        n_candidates: LHS ile üretilecek aday sayısı.

    Returns:
        (x_next, ei_max) demeti:
            x_next  — sonraki değerlendirilecek tasarım noktası (1, 3).
            ei_max  — bu noktanın EI değeri.
    """
    # LHS ile aday havuzu oluştur (her boyut kendi sınırlarında)
    sampler = qmc.LatinHypercube(d=INPUT_DIMENSION, seed=RANDOM_STATE)
    unit_samples = sampler.random(n=n_candidates)

    l_bounds = [b[0] for b in DESIGN_BOUNDS]
    u_bounds = [b[1] for b in DESIGN_BOUNDS]
    X_candidates = qmc.scale(unit_samples, l_bounds, u_bounds)

    # Tüm adaylar için EI hesapla
    ei_values = expected_improvement(X_candidates, surrogate, f_best)

    # En yüksek EI'li noktayı seç
    best_idx = np.argmax(ei_values)
    x_next = X_candidates[best_idx].reshape(1, -1)
    ei_max = ei_values[best_idx]

    return x_next, float(ei_max)


def generate_initial_doe(n_samples: int) -> np.ndarray:
    """
    İlk Deney Tasarımı (DoE) için Latin Hiperkup Örnekleme ile
    başlangıç noktaları üretir.

    LHS, girdi uzayını rastgele örneklemeden çok daha homojen kapsar
    ve başlangıç modeli için daha kaliteli eğitim verisi sağlar.

    Args:
        n_samples: Üretilecek başlangıç noktası sayısı.

    Returns:
        (n_samples, 3) boyutunda tasarım matrisi — [L, w, t].
    """
    sampler = qmc.LatinHypercube(d=INPUT_DIMENSION, seed=RANDOM_STATE)
    unit_samples = sampler.random(n=n_samples)

    l_bounds = [b[0] for b in DESIGN_BOUNDS]
    u_bounds = [b[1] for b in DESIGN_BOUNDS]
    X = qmc.scale(unit_samples, l_bounds, u_bounds)

    return X.astype(np.float64)
