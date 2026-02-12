"""
config.py
İHA kanat yapısal optimizasyonu için yapılandırma sabitleri ve parametreleri.

Tüm fiziksel sabitler, tasarım değişken sınırları, optimizasyon ayarları
ve dosya yolları bu dosyada merkezileştirilmiştir.
"""
import os
from pathlib import Path

# ══════════════════════════════════════════════════════════════
#  Dosya Yolları
# ══════════════════════════════════════════════════════════════
BASE_DIR: Path = Path(__file__).parent
MODEL_DIR: Path = BASE_DIR / "models"
RESULTS_DIR: Path = BASE_DIR / "results"

SURROGATE_PATH: Path = MODEL_DIR / "surrogate_gp.joblib"
HISTORY_PATH: Path = MODEL_DIR / "optimization_history.joblib"

# ══════════════════════════════════════════════════════════════
#  Fiziksel Sabitler (Alüminyum Konsol Kiriş)
# ══════════════════════════════════════════════════════════════
LOAD_FORCE: float = 100.0          # Uygulanan nokta yük (Newton)
YOUNG_MODULUS: float = 70e9         # Young Modülü — Alüminyum (Pa)
DENSITY: float = 2700.0            # Malzeme yoğunluğu — Alüminyum (kg/m³)

# ══════════════════════════════════════════════════════════════
#  Tasarım Değişkenleri ve Sınırları
# ══════════════════════════════════════════════════════════════
#  x₁: Kanat uzunluğu  L (m)    [0.3 — 1.5]
#  x₂: Kord genişliği  w (m)    [0.01 — 0.15]
#  x₃: Malzeme kalınlığı t (m)  [0.001 — 0.02]
BOUNDS_LENGTH: tuple[float, float] = (0.3, 1.5)
BOUNDS_WIDTH: tuple[float, float] = (0.01, 0.15)
BOUNDS_THICKNESS: tuple[float, float] = (0.001, 0.02)

DESIGN_BOUNDS: list[tuple[float, float]] = [
    BOUNDS_LENGTH,
    BOUNDS_WIDTH,
    BOUNDS_THICKNESS,
]
INPUT_DIMENSION: int = 3            # Tasarım değişken sayısı

# ══════════════════════════════════════════════════════════════
#  Kısıt Ayarları
# ══════════════════════════════════════════════════════════════
DEFLECTION_LIMIT: float = 0.05     # Maksimum izin verilen sehim (metre = 5 cm)
PENALTY_VALUE: float = 1e6          # Kısıt ihlali ceza değeri

# ══════════════════════════════════════════════════════════════
#  Simülasyon Ayarları
# ══════════════════════════════════════════════════════════════
SIMULATION_DELAY: float = 1.0      # Simülasyon maliyetini taklit eden gecikme (saniye)

# ══════════════════════════════════════════════════════════════
#  Surrogate Model (Gaussian Process) Ayarları
# ══════════════════════════════════════════════════════════════
GP_N_RESTARTS: int = 15             # Kernel optimizasyonu yeniden başlatma
GP_ALPHA: float = 1e-10             # Gürültü seviyesi (deterministik sim.)
RANDOM_STATE: int = 42              # Tekrarlanabilirlik tohumu

# ══════════════════════════════════════════════════════════════
#  Bayesian Optimizasyon / Aktif Öğrenme Ayarları
# ══════════════════════════════════════════════════════════════
N_INITIAL_SAMPLES: int = 15         # İlk Deney Tasarımı (DoE) örnek sayısı
N_ITERATIONS: int = 25              # Aktif öğrenme iterasyon sayısı
EI_XI: float = 0.01                 # Expected Improvement keşif parametresi (ξ)
EI_N_CANDIDATES: int = 5000         # EI optimizasyonu için aday sayısı

# ══════════════════════════════════════════════════════════════
#  Görselleştirme
# ══════════════════════════════════════════════════════════════
PLOT_ENABLED: bool = True
PLOT_DPI: int = 150

# ══════════════════════════════════════════════════════════════
#  Dizinleri Oluştur
# ══════════════════════════════════════════════════════════════
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
