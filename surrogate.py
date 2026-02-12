"""
surrogate.py
Gaussian Process Surrogate modelin yaşam döngüsünü yönetir.

Sorumluluklar:
  - Matern kernel ile GP modelinin oluşturulması.
  - Eğitim (fit), tahmin (predict) ve belirsizlik değerlendirmesi.
  - Modelin diske kaydedilmesi ve diskten yüklenmesi (Warm Start).
  - Girdi verilerinin otomatik standartlaştırılması.
"""
import os
import time
import joblib
import numpy as np
from typing import Tuple, Optional

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from config import (
    SURROGATE_PATH,
    GP_N_RESTARTS,
    GP_ALPHA,
    RANDOM_STATE,
)


class SurrogateModel:
    """
    Scikit-Learn Gaussian Process Regressor sarmalayıcısı.

    Bu sınıf, maliyetli fizik simülatörünün yaklaşım modelini oluşturur.
    Bayesian Optimizasyon döngüsünde her iterasyonda güncellenir ve
    Expected Improvement hesaplaması için ortalama (μ) ve standart
    sapma (σ) tahminleri sağlar.

    Kernel: Matern (ν=2.5)
        - Mühendislik fonksiyonları için RBF'den daha esnektir.
        - Fonksiyonun 2 kez türevlenebilir olduğunu varsayar (fiziksel).
        - Uzunluk ölçeği otomatik optimize edilir.

    Özellikler:
        - Girdi ölçekleme (StandardScaler) — GP performansını artırır.
        - normalize_y=True — hedef değerlerin otomatik normalizasyonu.
        - Warm Start — eğitilmiş model diske kaydedilip yeniden yüklenebilir.
    """

    def __init__(self) -> None:
        """GP modelini Matern kernel ile başlatır."""
        kernel = C(1.0, (1e-5, 1e6)) * Matern(
            length_scale=[1.0, 1.0, 1.0],       # Her boyut için ayrı ölçek
            length_scale_bounds=(1e-4, 1e4),
            nu=2.5,                              # 2 kez türevlenebilir
        )

        self.model = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=GP_N_RESTARTS,
            random_state=RANDOM_STATE,
            alpha=GP_ALPHA,
            normalize_y=True,           # Hedef normalizasyonu açık
        )

        self.scaler_X: Optional[StandardScaler] = None
        self.is_trained: bool = False
        self.training_time: float = 0.0
        self.n_training_points: int = 0

    # ─── Eğitim ────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Surrogate modeli verilen eğitim verisiyle eğitir.

        Girdi verileri otomatik standartlaştırılır. Kernel hiperparametreleri
        log-marginal-likelihood maksimizasyonu ile optimize edilir.

        Args:
            X: Tasarım parametreleri (n_samples, 3) — [L, w, t].
            y: Cezalandırılmış amaç değerleri (n_samples,).
        """
        print("  GP modeli eğitiliyor...")
        t0 = time.time()

        # Girdi ölçekleme
        self.scaler_X = StandardScaler()
        X_scaled = self.scaler_X.fit_transform(X)

        self.model.fit(X_scaled, y)
        self.is_trained = True
        self.n_training_points = len(X)
        self.training_time = time.time() - t0

        print(f"  GP eğitimi tamamlandı ({self.training_time:.2f}s, "
              f"{self.n_training_points} nokta).")
        print(f"  Optimize edilen kernel: {self.model.kernel_}")

    # ─── Tahmin ────────────────────────────────────────────

    def predict(
        self, X: np.ndarray, return_std: bool = False
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        """
        Eğitilmiş GP modeli ile tahmin yapar.

        Args:
            X: Tahmin noktaları (n_points, 3).
            return_std: True ise tahmin belirsizliğini (σ) de döndürür.

        Returns:
            Ortalama tahmin (μ), veya (μ, σ) demeti.

        Raises:
            RuntimeError: Model eğitilmemişse.
        """
        if not self.is_trained:
            raise RuntimeError("Model henüz eğitilmedi — önce fit() çağırın.")

        X_scaled = self.scaler_X.transform(X)
        return self.model.predict(X_scaled, return_std=return_std)

    # ─── Metrikler ─────────────────────────────────────────

    def evaluate_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Test verisi üzerinde performans metriklerini hesaplar.

        Args:
            X_test: Test girdi verileri.
            y_test: Test hedef değerleri.

        Returns:
            R², RMSE, MAE ve maksimum hata içeren sözlük.
        """
        y_pred = self.predict(X_test, return_std=False)
        return {
            "r2": float(r2_score(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "max_error": float(np.max(np.abs(y_test - y_pred))),
        }

    # ─── Kaydetme / Yükleme (Warm Start) ──────────────────

    def save(self) -> None:
        """
        Eğitilmiş GP modelini ve ölçekleyiciyi diske kaydeder (joblib).
        Warm Start desteği sağlar — bir sonraki çalıştırmada model
        diskten yüklenerek sıfırdan eğitim atlanır.
        """
        if not self.is_trained:
            print("  [Uyarı] Eğitilmemiş model kaydedilmeye çalışılıyor.")

        data = {
            "model": self.model,
            "scaler_X": self.scaler_X,
            "n_training_points": self.n_training_points,
        }
        joblib.dump(data, SURROGATE_PATH)
        print(f"  GP modeli kaydedildi → {SURROGATE_PATH}")

    def load(self) -> bool:
        """
        Daha önce kaydedilen GP modelini diskten yükler (Warm Start).

        Returns:
            Başarılıysa True, dosya bulunamazsa False.
        """
        if os.path.exists(SURROGATE_PATH):
            print(f"  Kayıtlı GP modeli bulundu → {SURROGATE_PATH}")
            data = joblib.load(SURROGATE_PATH)
            self.model = data["model"]
            self.scaler_X = data["scaler_X"]
            self.n_training_points = data.get("n_training_points", 0)
            self.is_trained = True
            print(f"  Model yüklendi ({self.n_training_points} eğitim noktası).")
            return True

        print("  Kayıtlı model bulunamadı.")
        return False
