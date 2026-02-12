# İHA Kanat Yapısal Optimizasyonu — Surrogate Modelleme

**Bayesian Optimizasyon** ve **Aktif Öğrenme** ile İHA (drone) kanat tasarımının ağırlık minimizasyonu. Yapısal güvenlik kısıtı (maksimum sehim) altında en hafif kanat geometrisini otomatik olarak bulur.

---

## İçindekiler

- [Problem Tanımı](#problem-tanımı)
- [Fizik Motoru](#fizik-motoru)
- [Sistem Mimarisi](#sistem-mimarisi)
- [Expected Improvement (EI) Nasıl Çalışır?](#expected-improvement-ei-nasıl-çalışır)
- [Proje Yapısı](#proje-yapısı)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Yapılandırma](#yapılandırma)
- [Çıktılar ve Görselleştirme](#çıktılar-ve-görselleştirme)
- [Başarı Kriterleri](#başarı-kriterleri)

---

## Problem Tanımı

Bir İHA kanadı tasarlamak istiyoruz. Amaç:

|                          |                                         |
| ------------------------ | --------------------------------------- |
| **MİNİMİZE ET**          | Kanat kütlesi (kg)                      |
| **KISIT**                | Sehim (δ) < 5 cm (0.05 m)               |
| **TASARIM DEĞİŞKENLERİ** | Uzunluk (L), Genişlik (w), Kalınlık (t) |

Fizik simülatörü **hesaplama açısından maliyetlidir** — her çağrı ~1 saniye sürer. Bu yüzden mümkün olduğunca az simülasyon çağrısıyla en iyi tasarımı bulmamız gerekir.

**Çözüm:** Gaussian Process surrogate modeli fizik motorunu yaklaşık olarak öğrenir. Expected Improvement edinim fonksiyonu ise en bilgilendirici noktaları seçerek simülasyon bütçesini verimli kullanır.

---

## Fizik Motoru

Euler–Bernoulli konsol kiriş teorisine dayanan analitik model:

### Sabitler

| Parametre            | Değer    | Birim          |
| -------------------- | -------- | -------------- |
| Uygulanan Kuvvet (F) | 100      | N              |
| Young Modülü (E)     | 70 × 10⁹ | Pa (Alüminyum) |
| Yoğunluk (ρ)         | 2700     | kg/m³          |

### Formüller

**Atalet Momenti (dikdörtgen kesit):**
$$I = \frac{w \cdot t^3}{12}$$

**Sehim (serbest uçta nokta yük):**
$$\delta = \frac{F \cdot L^3}{3 \cdot E \cdot I}$$

**Kütle:**
$$m = L \cdot w \cdot t \cdot \rho$$

### Tasarım Değişken Sınırları

| Değişken     | Alt Sınır | Üst Sınır | Birim |
| ------------ | --------- | --------- | ----- |
| Uzunluk (L)  | 0.30      | 1.50      | m     |
| Genişlik (w) | 0.01      | 0.15      | m     |
| Kalınlık (t) | 0.001     | 0.020     | m     |

---

## Sistem Mimarisi

```
┌─────────────────────────────────────────────────────────┐
│                   Bayesian Optimizasyon                  │
│                                                         │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │ Başlangıç │───▶│  GP Surrogate │◀──▶│  Expected    │  │
│  │ DoE (LHS) │    │  (Matern K.) │    │  Improvement │  │
│  └──────────┘    └──────┬───────┘    └──────┬───────┘  │
│                         │                    │          │
│                         │   Sonraki Aday     │          │
│                         ▼                    │          │
│               ┌──────────────────┐           │          │
│               │  Fizik Motoru    │───────────┘          │
│               │  (Kara Kutu)     │                      │
│               │  time.sleep(1s)  │                      │
│               └──────────────────┘                      │
│                                                         │
│  Döngü: Eğit → EI → Simüle → Güncelle → Tekrarla      │
└─────────────────────────────────────────────────────────┘
```

### Kısıt İşleme — Cezalandırılmış Amaç Fonksiyonu

Surrogate model, doğrudan fiziksel değerleri değil, **cezalandırılmış amaç fonksiyonunu** öğrenir:

```
Eğer δ ≤ 0.05 m  →  Amaç = Kütle          (geçerli tasarım)
Eğer δ > 0.05 m  →  Amaç = 10⁶ + ihlal    (cezalandırılmış)
```

Bu sayede model, kısıt sınırının "güvenli" tarafını keşfeder ve oraya yönelir.

---

## Expected Improvement (EI) Nasıl Çalışır?

Expected Improvement, Bayesian Optimizasyonun "beynidir". Her aday noktanın **beklenen iyileşme miktarını** hesaplar.

### Formül (Minimizasyon)

$$\text{EI}(\mathbf{x}) = (f_{\text{best}} - \mu(\mathbf{x}) - \xi) \cdot \Phi(Z) + \sigma(\mathbf{x}) \cdot \phi(Z)$$

burada:

$$Z = \frac{f_{\text{best}} - \mu(\mathbf{x}) - \xi}{\sigma(\mathbf{x})}$$

| Sembol               | Anlam                                              |
| -------------------- | -------------------------------------------------- |
| $f_{\text{best}}$    | Şimdiye kadarki en iyi (en düşük) amaç değeri      |
| $\mu(\mathbf{x})$    | Surrogate modelin ortalama tahmini                 |
| $\sigma(\mathbf{x})$ | Surrogate modelin belirsizlik tahmini (std)        |
| $\xi$                | Keşif parametresi (> 0 → daha fazla keşif)         |
| $\Phi$               | Standart normal kümülatif dağılım fonksiyonu (CDF) |
| $\phi$               | Standart normal olasılık yoğunluk fonksiyonu (PDF) |

### İki Kuvvet Dengesi

1. **Keşif (Exploration):** $\sigma(\mathbf{x})$ yüksekse → belirsiz bölge → EI yükselir → model bu bölgeyi araştırır.
2. **Sömürü (Exploitation):** $\mu(\mathbf{x})$ düşükse (f_best'ten daha iyi) → EI yükselir → model bu bölgeyi ince ayarlar.

EI sayesinde optimizasyon, bilinmeyen bölgeleri keşfetme ile bilinen iyi bölgeleri iyileştirme arasında **otomatik denge** kurar.

---

## Proje Yapısı

```
Surrogate_Modelling/
├── config.py          # Fiziksel sabitler, sınırlar, optimizasyon ayarları
├── physics.py         # Maliyetli kara kutu fizik simülatörü
├── surrogate.py       # GP Surrogate modeli (fit/predict/save/load)
├── optimizer.py       # Expected Improvement & aday seçimi
├── utils.py           # Görselleştirme & raporlama
├── main.py            # Aktif öğrenme döngüsü (orkestrasyon)
├── requirements.txt   # Python bağımlılıkları
├── README.md          # Bu dosya
├── models/            # Kaydedilen modeller (Warm Start)
│   ├── surrogate_gp.joblib
│   └── optimization_history.joblib
├── results/           # Oluşturulan grafikler
│   ├── yakinlasma.png
│   ├── parametre_evrimi.png
│   ├── kesif_haritasi.png
│   └── kutle_sehim.png
└── venv/              # Python sanal ortamı
```

---

## Kurulum

### Gereksinimler

- Python 3.10+
- NumPy, Scikit-Learn, SciPy, Matplotlib, Joblib

### Adımlar

```bash
# 1. Proje klasörüne gir
cd Surrogate_Modelling

# 2. Sanal ortam oluştur ve aktifle
python -m venv venv

# Windows:
venv\Scripts\activate

# Linux/macOS:
source venv/bin/activate

# 3. Bağımlılıkları yükle
pip install -r requirements.txt
```

---

## Kullanım

### Optimizasyonu Çalıştır

```bash
python main.py
```

Program şunları otomatik yapar:

1. **15 başlangıç noktası** üretir (Latin Hiperkup Örnekleme).
2. Her birini fizik simülatöründe değerlendirir (~15 saniye).
3. GP surrogate modelini eğitir.
4. **25 aktif öğrenme iterasyonu** çalıştırır (~25 saniye).
5. En iyi tasarımı raporlar.
6. 4 analiz grafiği üretir.

**Toplam süre:** ~40–45 saniye (yapay gecikme dahil).

### Warm Start (Devam Etme)

Program bir kez çalıştıktan sonra model ve geçmiş `models/` klasörüne kaydedilir. Tekrar çalıştırıldığında bu dosyaları yükleyerek **kaldığı yerden devam eder** — başlangıç simülasyonları tekrarlanmaz.

Sıfırdan başlamak için:

```bash
# Windows:
del models\surrogate_gp.joblib models\optimization_history.joblib

# Linux/macOS:
rm models/surrogate_gp.joblib models/optimization_history.joblib

python main.py
```

---

## Yapılandırma

Tüm ayarlar [config.py](config.py) dosyasında merkezileştirilmiştir:

### Fiziksel Sabitler

| Parametre       | Varsayılan | Açıklama                 |
| --------------- | ---------- | ------------------------ |
| `LOAD_FORCE`    | 100.0 N    | Uygulanan nokta yük      |
| `YOUNG_MODULUS` | 70e9 Pa    | Young modülü (Alüminyum) |
| `DENSITY`       | 2700 kg/m³ | Malzeme yoğunluğu        |

### Kısıtlar

| Parametre          | Varsayılan | Açıklama                        |
| ------------------ | ---------- | ------------------------------- |
| `DEFLECTION_LIMIT` | 0.05 m     | Maks. izin verilen sehim (5 cm) |
| `PENALTY_VALUE`    | 1e6        | Kısıt ihlali ceza değeri        |
| `SIMULATION_DELAY` | 1.0 s      | Yapay gecikme süresi            |

### Optimizasyon Ayarları

| Parametre           | Varsayılan | Açıklama                       |
| ------------------- | ---------- | ------------------------------ |
| `N_INITIAL_SAMPLES` | 15         | Başlangıç DoE örnek sayısı     |
| `N_ITERATIONS`      | 25         | Aktif öğrenme iterasyon sayısı |
| `EI_XI`             | 0.01       | EI keşif parametresi (ξ)       |
| `EI_N_CANDIDATES`   | 5000       | EI aday havuzu boyutu          |

### GP Model Ayarları

| Parametre       | Varsayılan | Açıklama                              |
| --------------- | ---------- | ------------------------------------- |
| `GP_N_RESTARTS` | 15         | Kernel optimizasyonu yeniden başlatma |
| `GP_ALPHA`      | 1e-10      | Gürültü seviyesi                      |

---

## Çıktılar ve Görselleştirme

### Konsol Çıktısı

```
  OPTİMİZASYON SONUÇ RAPORU
============================================================
  Toplam Değerlendirme:    40
  Geçerli Tasarımlar:      28 / 40
  ─────────────────────────────────────
  EN İYİ TASARIM:
    Uzunluk (L):           0.30012 m
    Genişlik (w):          0.01023 m
    Kalınlık (t):          0.003421 m
    Kütle:                 0.02798 kg
    Sehim (δ):             0.048921 m
    Kısıt Durumu:          GEÇERLİ ✓
    Güvenlik Payı:         2.2%
============================================================
```

### Grafikler (`results/` klasörü)

| Dosya                  | Açıklama                                                        |
| ---------------------- | --------------------------------------------------------------- |
| `yakinlasma.png`       | İterasyona göre en iyi amaç değeri — optimizasyonun yakınsaması |
| `parametre_evrimi.png` | L, w, t'nin iterasyon boyunca değişimi                          |
| `kesif_haritasi.png`   | (L, t) uzayında ziyaret edilen noktalar — keşif & sömürü        |
| `kutle_sehim.png`      | Kütle vs sehim dağılımı — kısıt sınırı ile                      |

---

## Başarı Kriterleri

| Kriter            | Hedef            | Açıklama                                              |
| ----------------- | ---------------- | ----------------------------------------------------- |
| **Kısıt Sağlama** | δ < 0.05 m       | En iyi tasarım güvenli olmalı                         |
| **Yakınsama**     | ≤ 20 iterasyon   | 20 iterasyon içinde geçerli minimum bulunmalı         |
| **Keşif/Sömürü**  | Görsel doğrulama | Grafiklerde hem keşif hem sömürü davranışı gözlenmeli |
| **Modülerlik**    | 6 ayrı dosya     | Her modül tek sorumluluk ilkesine uygun               |
| **Warm Start**    | Devam edebilme   | Model ve geçmiş kaydedilip yeniden yüklenebilmeli     |

---

## Teknik Notlar

- **Matern Kernel (ν=2.5):** Fonksiyonun 2 kez türevlenebilir olduğunu varsayar. Fiziksel simülasyonlar için RBF'den daha uygun.
- **Anizotropik Kernel:** Her tasarım değişkeni için ayrı uzunluk ölçeği — farklı ölçeklerdeki değişkenleri doğru ele alır.
- **normalize_y:** GP hedef değerlerini otomatik normalize eder — büyük ceza değerleriyle küçük kütle değerlerini dengeler.
- **LHS Örnekleme:** Latin Hiperkup, rastgele örneklemeden çok daha homojen uzay kapsama sağlar.

---

## Lisans

Bu proje eğitim ve araştırma amaçlıdır.
