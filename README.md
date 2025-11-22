# Weather Forecasting Using MLP with Backpropagation Algorithm

## Overview

This project demonstrates short-term weather (temperature) forecasting using a manually implemented Multi-Layer Perceptron (MLP) neural network with the backpropagation algorithm. The model predicts the next day's temperature based on the previous 5 days of temperature, humidity, and wind speed.

## Features

- Manual MLP implementation (no deep learning frameworks)
- Input: 15 features (5 days × [temperature, humidity, wind speed])
- Output: Next day’s temperature (regression)
- Training with backpropagation, L2 regularization, learning rate decay, early stopping, and He initialization
- Data preprocessing: Z-score normalization, one-hot encoding for categorical features
- Evaluation: MSE, MAE, RMSE, and visualizations (loss curve, prediction vs actual, error distribution)
- Baseline comparison with persistence model

## Dataset

- **File:** `air_quality_health_dataset.csv`
- **Samples:** 3000 days (rows)
- **Features:** temperature, humidity, wind_speed, region, date, and others
- **Target:** temperature (°C)
- **Preprocessing:** Drop date, one-hot encode region, standardize features

## Model Architecture

```
Input Layer:      15 neurons (5 temp + 5 humidity + 5 wind_speed)
        │
        ▼
Hidden Layer 1:   64 neurons, ReLU
        │
        ▼
Hidden Layer 2:   32 neurons, ReLU
        │
        ▼
Output Layer:      1 neuron (temperature prediction)
```

- **Total Parameters:** 3137
- **Activation:** ReLU (hidden), Linear (output)
- **Loss:** Mean Squared Error (MSE)
- **Optimizer:** Manual gradient descent with learning rate decay

## Usage

1. Clone the repository and open in Jupyter or VS Code.
2. Ensure all dependencies are installed: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.
3. Open and run `Tugas_JST.ipynb` to:
   - Load and preprocess the dataset
   - Train the MLP model
   - Evaluate and visualize results

## Evaluation Metrics

- **MSE (Mean Squared Error)**
- **MAE (Mean Absolute Error)**
- **RMSE (Root Mean Squared Error)**
- **Visualizations:** Loss curve, prediction vs actual, error distribution

## Sample Results

- **Test MAE:** 4.31°C (for data with high variability, CV 16–22%)
- **Test RMSE:** 5.40°C
- **No overfitting:** Train/val/test loss are close
- **Best performance:** Moderate temperature range (20–30°C)
- **Limitation:** Model struggles with extreme values (10–15°C, 30–35°C)

## Recommendations for Improvement

- Add temporal and aggregate features (day of week, rolling mean/std, lag features)
- Increase window size to 7–10 days
- Try sequence models (LSTM, GRU) for better temporal dependency
- Hyperparameter tuning (learning rate, regularization, batch size)
- Data augmentation for rare/extreme events

## Project Files

- `Tugas_JST.ipynb` — Main notebook (code, explanations, visualizations)
- `air_quality_health_dataset.csv` — Example dataset
- `LAPORAN_PREDIKSI_SUHU.md` — Full project report (dataset, architecture, results, recommendations)

## License

This project is for educational and research purposes.

---

**Contact:** Scorpian Erickda — https://github.com/scorpianerc/ 

---