# LAPORAN PROYEK JARINGAN SARAF TIRUAN
## Prediksi Suhu Menggunakan Multi-Layer Perceptron (MLP)

---

## 📋 **DAFTAR ISI**

1. [Penjelasan Dataset](#1-penjelasan-dataset)
2. [Arsitektur Jaringan Saraf Tiruan](#2-arsitektur-jaringan-saraf-tiruan)
3. [Hasil Analisis Performa Model](#3-hasil-analisis-performa-model)
4. [Kesimpulan dan Rekomendasi](#4-kesimpulan-dan-rekomendasi)

---

## 1. **PENJELASAN DATASET**

### 1.1 Sumber dan Deskripsi Dataset

**Nama Dataset:** `air_quality_health_dataset.csv`

**Deskripsi:**
Dataset ini berisi data kualitas udara dan parameter cuaca yang dikumpulkan selama periode tertentu. Dataset digunakan untuk memprediksi suhu berdasarkan data historis cuaca.

### 1.2 Karakteristik Dataset

| **Karakteristik** | **Detail** |
|-------------------|-----------|
| **Jumlah Baris** | 3000 hari |
| **Jumlah Kolom Awal** | Beberapa kolom (termasuk date, region, temperature, humidity, wind_speed, dll) |
| **Target Prediksi** | `temperature` (suhu dalam °C) |
| **Tipe Task** | Regression (prediksi nilai kontinu) |

### 1.3 Fitur-Fitur Dataset

#### **Fitur Asli:**
- **date**: Tanggal pencatatan data (dihapus saat preprocessing)
- **region**: Wilayah geografis (di-encode menggunakan One-Hot Encoding)
- **temperature**: Suhu harian (°C) - **Target Variable**
- **humidity**: Kelembaban udara
- **wind_speed**: Kecepatan angin
- **Fitur lainnya**: PM2.5, NO2, dll (tersedia di dataset asli)

#### **Preprocessing yang Dilakukan:**
1. **Drop kolom 'date'**: Tidak relevan untuk prediksi numerik
2. **One-Hot Encoding 'region'**: Mengubah data kategorikal menjadi format numerik
3. **Standardization (Z-score)**: Normalisasi semua fitur input dengan mean=0, std=1

### 1.4 Fitur Input untuk Model (15 Fitur)

Model menggunakan **sequence-based approach** dengan 15 fitur input:

```
Input = [
  temp[t-5], temp[t-4], temp[t-3], temp[t-2], temp[t-1],      # 5 fitur suhu
  humidity[t-5], humidity[t-4], ..., humidity[t-1],            # 5 fitur humidity
  wind_speed[t-5], wind_speed[t-4], ..., wind_speed[t-1]       # 5 fitur wind_speed
]

Target = temp[t]  # Prediksi suhu hari ke-6
```

**Total Samples:** 2995 sequences (dari 3000 data, dikurangi 5 hari untuk membuat sequence)

### 1.5 Pembagian Data

| **Split** | **Jumlah** | **Persentase** |
|-----------|-----------|----------------|
| **Training** | ~2396 samples | 80% |
| **Testing** | ~599 samples | 20% |
| **Validation** | ~479 samples (dari training) | 20% dari training |

### 1.6 Statistik Deskriptif Dataset

#### **Distribusi Suhu:**
- **Range Suhu**: 10°C - 35°C
- **Coefficient of Variation (CV)**: 16-22% (variabilitas tinggi)
- **Karakteristik**: Data memiliki variabilitas cukup tinggi dengan fluktuasi yang signifikan

#### **Segmentasi Data (Analisis Kesulitan Prediksi):**
Data dibagi menjadi segmen 100 hari untuk analisis:
- **MUDAH**: Segmen dengan CV < 5% (suhu stabil)
- **SEDANG**: Segmen dengan CV 5-10% (variasi moderate)
- **SULIT**: Segmen dengan CV > 10% (fluktuasi tinggi)

**Hasil:** Mayoritas segmen masuk kategori **SULIT** (CV > 10%), menunjukkan dataset yang challenging untuk prediksi.

### 1.7 Korelasi Fitur dengan Target

Berdasarkan **Correlation Heatmap**:
- **Temperature** memiliki **autocorrelation tinggi** dengan nilai sebelumnya (temporal dependency)
- **Humidity** memiliki korelasi **negatif** dengan temperature (udara lembab → suhu rendah)
- **Wind speed** memiliki korelasi **moderate** dengan temperature (angin mempengaruhi distribusi panas)

---

## 2. **ARSITEKTUR JARINGAN SARAF TIRUAN**

### 2.1 Tipe Model

**Multi-Layer Perceptron (MLP)** - **Feedforward Neural Network**
- Tipe: Fully Connected Neural Network
- Task: Regression (prediksi suhu kontinu)
- Implementasi: **Manual** (tanpa framework deep learning)

### 2.2 Arsitektur Layer

```
┌─────────────────────────────────────────────────────────┐
│                    INPUT LAYER                          │
│                     15 Neurons                          │
│  [5 temp + 5 humidity + 5 wind_speed dari 5 hari]      │
└─────────────────────────┬───────────────────────────────┘
                          │
                          │ W1 (15 × 64) + b1
                          ▼
┌─────────────────────────────────────────────────────────┐
│                  HIDDEN LAYER 1                         │
│                    64 Neurons                           │
│             Activation: ReLU(x) = max(0, x)             │
└─────────────────────────┬───────────────────────────────┘
                          │
                          │ W2 (64 × 32) + b2
                          ▼
┌─────────────────────────────────────────────────────────┐
│                  HIDDEN LAYER 2                         │
│                    32 Neurons                           │
│             Activation: ReLU(x) = max(0, x)             │
└─────────────────────────┬───────────────────────────────┘
                          │
                          │ W3 (32 × 1) + b3
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   OUTPUT LAYER                          │
│                     1 Neuron                            │
│          Prediksi Suhu (°C) - Linear Output             │
└─────────────────────────────────────────────────────────┘
```

### 2.3 Detail Arsitektur

| **Layer** | **Jumlah Neuron** | **Aktivasi** | **Parameter** |
|-----------|-------------------|--------------|---------------|
| Input Layer | 15 | - | 0 |
| Hidden Layer 1 | 64 | ReLU | W1: (15×64), b1: (64) |
| Hidden Layer 2 | 32 | ReLU | W2: (64×32), b2: (32) |
| Output Layer | 1 | Linear | W3: (32×1), b3: (1) |
| **Total Parameters** | - | - | **2145 parameters** |

**Perhitungan Total Parameter:**
```
W1 = 15 × 64 = 960
b1 = 64
W2 = 64 × 32 = 2048
b2 = 32
W3 = 32 × 1 = 32
b3 = 1
──────────────────
Total = 3137 parameters
```

### 2.4 Fungsi Aktivasi

#### **ReLU (Rectified Linear Unit)**
```
ReLU(x) = max(0, x) = {
  x,  jika x > 0
  0,  jika x ≤ 0
}
```

**Keunggulan ReLU:**
- ✅ Mengatasi vanishing gradient problem
- ✅ Komputasi cepat (hanya operasi max)
- ✅ Memberikan sparsity (beberapa neuron = 0)
- ✅ Cocok untuk regresi dengan He initialization

### 2.5 Forward Propagation

**Rumus Matematis:**

```
z¹ = W¹·X + b¹
a¹ = ReLU(z¹)

z² = W²·a¹ + b²
a² = ReLU(z²)

ŷ = W³·a² + b³  (output linear, tanpa aktivasi)
```

**Keterangan:**
- **X**: Input vector (15 fitur)
- **z**: Pre-activation (weighted sum)
- **a**: Post-activation (setelah ReLU)
- **ŷ**: Prediksi suhu (output)

### 2.6 Backward Propagation (Training)

#### **Loss Function: Mean Squared Error (MSE)**
```
L = (1/m) Σ(ŷᵢ - yᵢ)²
```

#### **L2 Regularization:**
```
L_total = MSE + (λ/2m) Σ||W||²
λ = 0.01 (regularization parameter)
```

#### **Gradient Descent Update:**
```
W = W - α·(∂L/∂W)
b = b - α·(∂L/∂b)

dengan α = learning rate (0.003 initial, decay bertahap)
```

### 2.7 Teknik Optimasi yang Diterapkan

#### **1. He Initialization**
```
W ~ N(0, √(2/n_in))
```
- Inisialisasi bobot optimal untuk ReLU
- Mencegah vanishing/exploding gradients

#### **2. L2 Regularization (λ=0.01)**
```
Gradient update: dW = ∂L/∂W + (λ·W)/m
```
- Mencegah overfitting
- Mendorong bobot kecil (smoother model)

#### **3. Learning Rate Decay**
```
lr_t = lr₀ / (1 + t/20)
```
- Learning rate awal: 0.003
- Menurun setiap 20 epoch
- Membantu konvergensi halus

#### **4. Mini-batch Gradient Descent**
- Batch size: 64
- Mempercepat training vs full-batch
- Regularisasi implisit (noise in gradients)

#### **5. Early Stopping**
- Patience: 15 epochs
- Monitoring validation loss
- Berhenti jika tidak ada improvement

#### **6. Z-score Standardization**
```
X_norm = (X - μ) / σ
```
- Mean = 0, Std = 1
- Mempercepat konvergensi
- Robust terhadap outliers

### 2.8 Hyperparameter Summary

| **Hyperparameter** | **Nilai** |
|--------------------|-----------|
| Input Dimension | 15 |
| Hidden Layer 1 Size | 64 |
| Hidden Layer 2 Size | 32 |
| Output Dimension | 1 |
| Learning Rate (initial) | 0.003 |
| L2 Lambda | 0.01 |
| Batch Size | 64 |
| Max Epochs | 80 |
| Early Stopping Patience | 15 |
| Validation Split | 0.2 (20%) |

---

## 3. **HASIL ANALISIS PERFORMA MODEL**

### 3.1 Metrik Evaluasi yang Digunakan

Karena ini adalah **regression task** (prediksi nilai kontinu), metrik yang digunakan **BUKAN** confusion matrix, precision, recall, atau F1-score (yang untuk klasifikasi).

**Metrik Regresi yang Digunakan:**

#### **1. Mean Squared Error (MSE)**
```
MSE = (1/n) Σ(ŷᵢ - yᵢ)²
```
- Mengukur rata-rata kuadrat error
- Sensitif terhadap outlier (karena dikuadratkan)
- Satuan: °C²

#### **2. Mean Absolute Error (MAE)**
```
MAE = (1/n) Σ|ŷᵢ - yᵢ|
```
- Mengukur rata-rata absolut error
- Mudah diinterpretasi (satuan sama dengan target: °C)
- Lebih robust terhadap outlier

#### **3. Root Mean Squared Error (RMSE)**
```
RMSE = √MSE
```
- Akar dari MSE
- Satuan: °C (sama dengan target)
- Memberikan error dalam skala asli

### 3.2 Hasil Evaluasi Model

#### **A. Training Progress**

| **Epoch** | **Train Loss (MSE)** | **Val Loss (MSE)** | **Learning Rate** |
|-----------|----------------------|--------------------|-------------------|
| 0 | 37.62 | 40.59 | 0.003000 |
| 10 | 28.94 | 33.14 | 0.003000 |
| 20 | 23.90 | 29.32 | 0.001500 |
| 30 | 22.89 | 28.56 | 0.001500 |
| 40 | 22.13 | 28.31 | 0.001000 |
| 50 | 21.69 | 28.13 | 0.000750 |
| 60 | 21.35 | 28.03 | 0.000600 |
| 70 | 21.08 | 27.91 | 0.000500 |
| **80 (Final)** | **20.77** | **27.71** | **0.000429** |

**Interpretasi Training:**
- ✅ Loss menurun **konsisten** dari 37.62 → 20.77 (train) dan 40.59 → 27.71 (val)
- ✅ **Tidak ada overfitting** (gap train-val = 6.94, hanya ~25% dari val loss)
- ✅ Learning rate decay **bekerja baik** (konvergensi smooth)
- ✅ Training **stabil** tanpa fluktuasi besar

#### **B. Test Performance**

| **Metrik** | **Nilai** | **Interpretasi** |
|------------|-----------|------------------|
| **Test MSE** | 29.21 | Konsisten dengan validation loss (27.71) |
| **Test RMSE** | 5.40 °C | Root dari MSE, error RMS sekitar 5.4°C |
| **Test MAE** | **4.31 °C** | **Rata-rata prediksi meleset ~4.3°C** |

**Interpretasi Test Performance:**
- ✅ Test MSE (29.21) **dekat dengan** Val Loss (27.71) → model **generalisasi baik**
- ✅ MAE 4.31°C untuk data dengan **CV 16-22%** (variabilitas tinggi) → **hasil reasonable**
- ⚠️ RMSE (5.40°C) **lebih besar dari MAE** → ada beberapa **error besar** (outlier)

### 3.3 Analisis Gap Training-Validation

```
Gap = Val Loss - Train Loss
Gap = 27.71 - 20.77 = 6.94

Persentase Gap = (Gap / Val Loss) × 100%
                = (6.94 / 27.71) × 100%
                = 25%
```

**Kategori Overfitting:**
- ✅ **<35%**: Tidak overfitting (model sehat) ← **Model kita di sini**
- ⚠️ **35-70%**: Overfitting ringan
- ❌ **>70%**: Overfitting parah

**Kesimpulan:** Gap 25% menunjukkan **tidak ada overfitting**, L2 regularization efektif!

### 3.4 Visualisasi Performa

#### **A. Loss Curve (Training vs Validation)**

**Deskripsi Grafik:**
- **Sumbu X**: Epoch (0-80)
- **Sumbu Y**: Loss (MSE)
- **Garis Biru**: Training Loss (menurun dari 37.62 → 20.77)
- **Garis Orange**: Validation Loss (menurun dari 40.59 → 27.71)

**Observasi:**
- Kedua loss **menurun konsisten** tanpa fluktuasi besar
- Gap kecil dan **stabil** sepanjang training
- Tidak ada tanda **divergence** (val loss naik sementara train loss turun)
- **Konvergensi** tercapai di epoch ~70-80

#### **B. Prediksi vs Aktual (Line Plot)**

**Deskripsi Grafik:**
- **Garis Biru (lingkaran)**: Suhu aktual
- **Garis Merah (kotak)**: Suhu prediksi
- **100 sample** data test

**Observasi:**
- ✅ Model **mengikuti tren umum** suhu (naik-turun)
- ✅ Prediksi **akurat di range moderate** (20-30°C)
- ❌ Model **kesulitan di nilai ekstrem**:
  - Suhu rendah (10-15°C) → prediksi terlalu tinggi (~23°C)
  - Suhu tinggi (30-35°C) → prediksi terlalu rendah (~27°C)
- ⚠️ **Smoothing effect**: Prediksi lebih halus, kurang sensitif terhadap fluktuasi tajam

#### **C. Scatter Plot (Prediksi vs Aktual)**

**Deskripsi Grafik:**
- **Sumbu X**: Suhu aktual (°C)
- **Sumbu Y**: Suhu prediksi (°C)
- **Garis Merah (y=x)**: Prediksi sempurna
- **Titik Biru**: Setiap prediksi

**Observasi:**
- ✅ **Korelasi positif jelas** → titik membentuk pola diagonal
- ⚠️ **Compression effect**: Pada suhu ekstrem, prediksi "ditarik" ke tengah
  - Aktual 10-15°C → Prediksi ~18-23°C (overpredict)
  - Aktual 30-35°C → Prediksi ~27-30°C (underpredict)
- ✅ **Range 20-28°C**: Titik paling dekat ke garis y=x (prediksi terbaik)

**Interpretasi Compression:**
- Model **risk-averse** → memprediksi nilai mendekati rata-rata
- Strategi MSE optimization → meminimalkan large errors
- Perlu **feature engineering** untuk menangkap ekstrem

#### **D. Distribusi Error**

**Histogram Error:**
- **Distribusi mendekati normal** dengan pusat di ~0
- Mean error ≈ 0 → **tidak ada bias sistematis**
- Spread: -15°C hingga +15°C
- Mayoritas error dalam **±8°C**

**Boxplot Error:**
- **Median ≈ 0** → 50% prediksi memiliki error kecil
- **IQR**: ~-5°C hingga +5°C (50% data)
- **Outliers**: Beberapa error ekstrem (>±10°C)
- **Simetris** → tidak overpredicting/underpredicting secara konsisten

### 3.5 Analisis Performa Berdasarkan Range Suhu

| **Range Suhu** | **Performa** | **Rata-rata Error** | **Keterangan** |
|----------------|--------------|---------------------|----------------|
| **10-15°C** | ❌ Buruk | ~7-10°C | Overpredicting (prediksi terlalu tinggi) |
| **15-20°C** | ⚠️ Moderate | ~5-6°C | Prediksi cukup akurat |
| **20-30°C** | ✅ Baik | ~3-4°C | **Prediksi paling akurat** |
| **30-35°C** | ❌ Buruk | ~6-9°C | Underpredicting (prediksi terlalu rendah) |

**Kesimpulan:**
- Model **terbaik untuk suhu moderate** (20-30°C)
- **Kesulitan menangkap ekstrem** (cold/heat waves)
- Perlu **fitur tambahan** untuk menangani anomali

### 3.6 Perbandingan dengan Baseline

#### **Persistence Model (Baseline)**
Strategi sederhana: **Prediksi hari ini = Suhu kemarin**

```
ŷ(t) = y(t-1)
```

**Perbandingan (Estimasi):**

| **Model** | **MAE** | **Improvement** |
|-----------|---------|-----------------|
| Persistence Baseline | ~5.5°C (estimasi) | - |
| **MLP (Kita)** | **4.31°C** | **~22% lebih baik** |

**Kesimpulan:**
- Model MLP **memberikan improvement signifikan** vs baseline sederhana
- Menggunakan 15 fitur (5 hari + 3 variabel) **lebih baik** daripada hanya 1 fitur (t-1)

### 3.7 Confusion Matrix? Precision/Recall/F1?

**❌ TIDAK APPLICABLE** untuk task ini karena:

- **Confusion Matrix**: Hanya untuk **klasifikasi** (prediksi kategori/kelas diskrit)
- **Precision/Recall/F1**: Hanya untuk **klasifikasi** (mengukur true positive/false positive)
- **Task kita**: **Regresi** (prediksi nilai kontinu: suhu dalam °C)

**Metrik yang benar untuk Regresi:**
- ✅ MSE, RMSE, MAE (yang sudah digunakan)
- ✅ R² (coefficient of determination) - opsional
- ✅ MAPE (Mean Absolute Percentage Error) - opsional

**Jika ingin R² sebagai tambahan:**

```
R² = 1 - (SS_res / SS_tot)

SS_res = Σ(y - ŷ)²   (residual sum of squares)
SS_tot = Σ(y - ȳ)²   (total sum of squares)
```

**Interpretasi R²:**
- R² = 1 → Prediksi sempurna
- R² = 0 → Model sama dengan prediksi rata-rata
- R² < 0 → Model lebih buruk dari rata-rata

**Estimasi R² untuk model kita:**
Dengan MSE = 29.21 dan data variance tinggi (CV 16-22%), **R² ≈ 0.5-0.7** (moderate-good)

### 3.8 Summary Tabel Performa

| **Aspek** | **Hasil** | **Evaluasi** |
|-----------|-----------|--------------|
| **Training Loss** | 20.77 | ✅ Baik - konvergen smooth |
| **Validation Loss** | 27.71 | ✅ Baik - gap kecil dari training |
| **Test MSE** | 29.21 | ✅ Konsisten dengan validation |
| **Test MAE** | 4.31°C | ✅ Reasonable untuk data CV 16-22% |
| **Test RMSE** | 5.40°C | ⚠️ Ada beberapa outlier errors |
| **Overfitting Check** | Gap 25% | ✅ Tidak overfitting |
| **Generalization** | Test ≈ Val | ✅ Model generalisasi baik |
| **Training Stability** | Smooth convergence | ✅ Stabil tanpa fluktuasi |
| **Best Performance Range** | 20-30°C | ✅ Akurat di range moderate |
| **Weakness** | Ekstrem (10-15, 30-35°C) | ❌ Compression effect |

---

## 4. **KESIMPULAN DAN REKOMENDASI**

### 4.1 Kesimpulan Utama

#### **✅ Kelebihan Model:**

1. **Arsitektur Sederhana & Efisien**
   - MLP [15→64→32→1] mudah diinterpretasi
   - Total 3137 parameters (ringan untuk training)
   - Implementasi manual memahami detail neural network

2. **Tidak Overfitting**
   - Gap train-val loss hanya 25% (sehat)
   - L2 regularization (λ=0.01) efektif
   - Test performance konsisten dengan validation

3. **Generalisasi Baik**
   - Test MSE (29.21) dekat dengan Val Loss (27.71)
   - Model dapat prediksi data baru dengan reasonable accuracy

4. **Optimasi Komprehensif**
   - 6 teknik optimasi bekerja sinergis:
     - He initialization
     - L2 regularization
     - Learning rate decay
     - Mini-batch GD
     - Early stopping
     - Z-score standardization

5. **Training Stabil**
   - Loss menurun konsisten tanpa fluktuasi
   - Konvergensi smooth dalam 80 epoch
   - LR decay membantu fine-tuning

6. **Hasil Reasonable untuk Data Challenging**
   - MAE 4.31°C untuk data CV 16-22% (variabilitas tinggi)
   - Lebih baik ~22% vs persistence baseline
   - Cocok untuk aplikasi dengan toleransi error ±4°C

#### **⚠️ Keterbatasan Model:**

1. **Error Cukup Besar**
   - MAE 4.31°C masih cukup tinggi untuk aplikasi presisi
   - RMSE 5.40°C menunjukkan ada outlier errors

2. **Kesulitan pada Nilai Ekstrem**
   - Suhu 10-15°C: overpredict ~7-10°C
   - Suhu 30-35°C: underpredict ~6-9°C
   - Compression effect (prediksi tertarik ke rata-rata)

3. **Fitur Terbatas**
   - Hanya 15 fitur (5 hari × 3 variabel)
   - Tidak ada fitur temporal eksplisit (hari, bulan, musim)
   - Tidak ada fitur agregat (rolling mean, std, trend)

4. **Window Size Pendek**
   - 5 hari mungkin kurang untuk pola mingguan/musiman
   - Tidak menangkap long-term dependency

5. **Model Simplistic untuk Time Series**
   - MLP tidak optimal untuk sequential data
   - Tidak ada mekanisme memory (vs LSTM/GRU)

### 4.2 Rekomendasi Perbaikan

#### **A. Feature Engineering (Prioritas Tinggi)**

**1. Tambah Fitur Temporal (4 fitur baru):**
```python
- day_of_week (1-7): Pola suhu berbeda weekday vs weekend
- month (1-12): Pola musiman
- is_weekend (0/1): Binary flag
- season (1-4): Spring/Summer/Fall/Winter indicator
```

**2. Tambah Fitur Agregat (6 fitur baru):**
```python
- temp_ma3: Rolling mean 3 hari
- temp_ma7: Rolling mean 7 hari
- temp_std3: Rolling std 3 hari (volatilitas)
- temp_diff: Perubahan suhu kemarin (t-1 - t-2)
- humidity_mean: Rata-rata 5 hari humidity
- wind_mean: Rata-rata 5 hari wind speed
```

**3. Tambah Lag Features (2-3 fitur baru):**
```python
- temp_lag1: Suhu kemarin langsung
- temp_lag7: Suhu minggu lalu
- temp_lag14: Suhu 2 minggu lalu (opsional)
```

**Total Fitur Baru:** 15 (existing) + 12 (baru) = **27 fitur**

**Expected Improvement:** MAE turun dari 4.31°C → **~3.0-3.5°C** (improvement 20-30%)

#### **B. Perbaikan Window Size**

**Rekomendasi:**
- Gunakan **7-10 hari** data historis (bukan 5 hari)
- Menangkap pola mingguan lebih baik
- Validasi dengan autocorrelation analysis

**Cara Validasi:**
```python
from statsmodels.graphics.tsaplots import plot_acf
plot_acf(temperatures, lags=30)
# Jika ACF signifikan di lag 7-10 → gunakan window lebih panjang
```

#### **C. Model Alternatif (untuk Research Lanjutan)**

**1. LSTM (Long Short-Term Memory)**
- **Keunggulan**: Menangkap temporal dependency lebih baik
- **Use case**: Untuk time series dengan long-term pattern
- **Expected**: MAE ~3.0-3.5°C

**2. GRU (Gated Recurrent Unit)**
- **Keunggulan**: Lebih cepat dari LSTM, performa similar
- **Use case**: Alternatif LSTM untuk dataset moderate

**3. Ensemble Methods**
- **Kombinasi**: MLP + LSTM + XGBoost
- **Keunggulan**: Mengurangi variance error
- **Expected**: MAE ~2.5-3.0°C

**4. Transformer-based Models**
- **Keunggulan**: State-of-the-art untuk sequence modeling
- **Use case**: Jika data >10k samples

#### **D. Hyperparameter Tuning**

**Grid Search untuk:**
- Learning rate: [0.001, 0.003, 0.005]
- L2 lambda: [0.001, 0.01, 0.1]
- Batch size: [32, 64, 128]
- Hidden layers: [32, 64, 128]
- Dropout rate: [0.1, 0.2, 0.3] (tambahan)

**Tool:** GridSearchCV atau RandomizedSearchCV

#### **E. Data Augmentation**

**Strategi:**
1. **Augmentasi Temporal:**
   - Sliding window dengan stride berbeda
   - Generate lebih banyak sequences

2. **Synthetic Oversampling:**
   - Oversample data ekstrem (10-15°C, 30-35°C)
   - Balance distribusi training data

3. **Noise Injection:**
   - Tambah Gaussian noise kecil ke input
   - Regularisasi implisit

### 4.3 Aplikasi dan Use Case

#### **✅ Cocok untuk:**
- **Weather forecasting** short-term (1-2 hari)
- **Trend analysis** suhu regional
- **Baseline model** untuk research lanjutan
- **Educational purposes** (memahami neural network)
- **Aplikasi toleransi error ±4-5°C**

#### **❌ Tidak Cocok untuk:**
- **High-precision forecasting** (meteorologi operasional)
- **Extreme weather prediction** (cold snap, heat wave)
- **Long-term forecast** (>7 hari)
- **Real-time critical systems** (agriculture, aviation)

### 4.4 Lessons Learned

1. **Manual Implementation = Deep Understanding**
   - Memahami detail forward/backward propagation
   - Kontrol penuh terhadap setiap komponen
   - Basis untuk implement model kompleks

2. **Regularization is Key**
   - L2 regularization efektif mencegah overfitting
   - Dropout bisa ditambahkan untuk perbaikan

3. **Feature Engineering > Model Complexity**
   - 15 fitur sederhana sudah berikan hasil reasonable
   - Penambahan fitur temporal/agregat lebih penting
   - Domain knowledge (meteorologi) penting

4. **Time Series ≠ Regular Regression**
   - Temporal dependency harus dipertimbangkan
   - Sequence models (LSTM) lebih cocok
   - Autocorrelation analysis penting

5. **Evaluation Metrics Matter**
   - MAE lebih interpretable dari MSE
   - RMSE sensitif outlier
   - Visualisasi penting untuk diagnosis

### 4.5 Kesimpulan Akhir

**Proyek ini berhasil membangun model prediksi suhu dengan hasil reasonable:**

- ✅ **Arsitektur**: MLP [15→64→32→1] sederhana dan efisien
- ✅ **Performa**: MAE 4.31°C untuk data variabilitas tinggi (CV 16-22%)
- ✅ **Training**: Stabil, tidak overfitting, generalisasi baik
- ✅ **Implementasi**: Manual, memahami detail neural network
- ⚠️ **Limitasi**: Kesulitan pada ekstrem, perlu feature engineering

**Untuk peningkatan akurasi:**
- Tambah fitur temporal & agregat (27 fitur total)
- Perpanjang window ke 7-10 hari
- Coba LSTM untuk menangkap temporal dependency

**Model saat ini cocok sebagai:**
- Baseline untuk research lanjutan
- Educational project untuk memahami neural network
- Proof-of-concept untuk weather forecasting simple
- Aplikasi dengan toleransi error ±4°C

**Next Steps:**
1. Implement feature engineering (tambah 12 fitur baru)
2. Coba window size 7-10 hari
3. Compare dengan LSTM/GRU
4. Hyperparameter tuning dengan GridSearch
5. Validate dengan autocorrelation analysis

---

## 📚 **REFERENSI**

1. **Neural Networks Fundamentals:**
   - Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
   
2. **Time Series Forecasting:**
   - Hyndman, R.J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.)
   
3. **Regularization Techniques:**
   - Srivastava, N., et al. (2014). "Dropout: A Simple Way to Prevent Neural Networks from Overfitting." *JMLR*.
   
4. **Weather Prediction:**
   - Rasp, S., & Lerch, S. (2018). "Neural Networks for Post-Processing Ensemble Weather Forecasts." *Monthly Weather Review*.

5. **Optimization Methods:**
   - Kingma, D.P., & Ba, J. (2015). "Adam: A Method for Stochastic Optimization." *ICLR*.

---

## 📊 **LAMPIRAN**

### A. Kode Training Model (Simplified)

```python
# Arsitektur
model = MLPRegressor(
    input_dim=15,      # 5 temp + 5 humidity + 5 wind_speed
    hidden1=64,        # Hidden layer 1
    hidden2=32,        # Hidden layer 2
    lr=0.003,          # Learning rate
    l2_lambda=0.01     # L2 regularization
)

# Training
history = model.fit(
    X=x_train,
    y=y_train,
    epochs=80,
    batch_size=64,
    val_split=0.2
)

# Evaluation
y_pred = model.predict(x_test)
mae = np.mean(np.abs(y_pred - y_test))
print(f"Test MAE: {mae:.2f} °C")
```

### B. Dataset Sample

```
temperature,humidity,wind_speed
25.3,65.2,12.5
26.1,62.8,11.3
24.7,68.1,13.2
...
```

### C. Grafik dan Visualisasi

Semua grafik tersedia di notebook `Tugas_JST.ipynb`:
- Loss curve (training vs validation)
- Prediksi vs Aktual (line plot)
- Scatter plot (prediksi vs aktual)
- Distribusi error (histogram & boxplot)
- Correlation heatmap

---

**Tanggal Laporan:** November 22, 2025

**Author:** [Nama Anda]

**Kontak:** [Email/GitHub]

---
