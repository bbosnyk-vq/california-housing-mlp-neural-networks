# California Housing Price Prediction (MLP / TensorFlow)

A neural networks course project comparing three Multi-Layer Perceptron (MLP) architectures on a tabular regression task: predicting the median house value (`median_house_value`, in USD) across California districts using 1990 census data.

**Goal:** evaluate how increasing network depth (hidden layers) and width (neurons per layer) affects prediction accuracy.

**Author:** Bohdan Bosniuk

## Dataset & Preprocessing

This project uses the **California Housing Prices** dataset (`housing.csv`) containing **20,640 districts** and **10 columns** (8 numerical features, 1 categorical feature `ocean_proximity`, and the target variable `median_house_value`).

* **Target (`median_house_value`):** ranges from **$14,999** to **$500,001** (mean: $206,856, median: $179,700, std: $115,396). Values are capped at **$500,001** in 965 districts.
* **Missing values:** only `total_bedrooms` has missing entries (207 rows, ~1%), imputed with the median computed **solely on the training set**.
* **Categorical encoding:** `ocean_proximity` (5 categories: `<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`) is one-hot encoded, producing **13 input features** total (8 numerical + 5 binary).
* **Train/test split:** **80% train** (16,512 samples) / **20% test** (4,128 samples) with `random_state=42`.
* **Feature scaling:** the 8 numerical columns are standardized using `StandardScaler` (`fit` on train only, `transform` on test) to prevent data leakage. The target variable `y` is kept in its original USD scale.

Dataset source: [Kaggle — California Housing Prices (Cam Nugent)](https://www.kaggle.com/datasets/camnugent/california-housing-prices)

## Model Architectures & Training Setup

| Model | Architecture | Hidden Layers | Neurons per Layer | Trainable Parameters |
| :--- | :--- | :---: | :---: | :---: |
| **Model 1** | `13-32-1` | 1 | 32 | 481 |
| **Model 2** | `13-64-32-1` | 2 | 64, 32 | 3,009 |
| **Model 3** | `13-128-64-32-1` | 3 | 128, 64, 32 | 12,161 |

**Shared training configuration (`3models.py`):**
* **Activation:** `ReLU` in hidden layers, `linear` at the output layer
* **Optimizer:** `Adam` (`learning_rate=0.001`)
* **Loss function:** `MSE` (Mean Squared Error)
* **Training loop:** `batch_size=128`, up to `300` epochs
* **Validation split:** `validation_split=0.2` (13,210 train / 3,302 validation samples)
* **Callback:** `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`
* **Reproducibility:** `tf.random.set_seed(42)`, `np.random.seed(42)`

## Test Set Results (4,128 samples)

A mean-prediction baseline (always predicting the training set mean price) is included for reference.

| Model | Epochs | MAE (USD) | RMSE (USD) | R² |
| :--- | :---: | :---: | :---: | :---: |
| **Model 1 (`13-32-1`)** | 300 | $138,821.66 | $171,422.47 | -1.2425 |
| **Model 2 (`13-64-32-1`)** | 300 | $47,197.01 | $66,572.65 | 0.6618 |
| **Model 3 (`13-128-64-32-1`)** | 300 | **$40,795.88** | **$59,600.76** | **0.7289** |
| *Baseline (mean price)* | — | $90,606.85 | $114,485.64 | ≈ 0 |

### Key Findings

* **Deeper and wider networks improved accuracy:** **Model 3 (`13-128-64-32-1`)** performed best across all metrics, explaining nearly **73% of price variance** (`R² = 0.7289`) with an average error of ~$40,796 (~19.7% of the mean house value).
* **Diminishing returns:** moving from Model 1 to Model 2 dropped MAE by over **$91,600**, while adding a third layer (Model 2 → Model 3) reduced MAE by another **$6,401** (-13.6%) at roughly **4× the parameter count** (3,009 → 12,161).
* **Model 1 underfitting / poor convergence:** the single-layer network failed to converge within 300 epochs on the unscaled USD target, performing worse than the constant mean baseline (1.53× higher MAE).
* **Limitations & next steps:** all three models ran the full 300 epochs (`EarlyStopping` did not trigger), suggesting they may not have fully converged. The gap between RMSE and MAE is likely driven by large errors on high-priced districts, particularly those capped at $500,001. Future improvements include scaling or log-transforming `y`, increasing epochs, and tuning the learning rate and layer sizes.

## Visualizations

> *Note: plot labels and titles are currently in Polish.*

Learning curves (`loss` vs. `val_loss`):
![Learning Curves](wykres_1_krzywe_uczenia.png)

MAE, RMSE, and R² comparison across models and baseline:
![Metrics Comparison](wykres_2_porownanie_metryk.png)

Actual vs. predicted values for the best model (Model 3):
![Actual vs Predicted](wykres_3_rzeczywiste_vs_przewidywane.png)

## Project Structure

```text
├── clearing_database.ipynb               # Data cleaning, one-hot encoding, scaling, and split
├── 3models.py                            # Training & evaluation of the 3 MLP models (.pkl output)
├── wykresy.py                            # Generates the 3 evaluation plots from wyniki_treningu.pkl
├── wykres_1_krzywe_uczenia.png           # MSE learning curves (train/val)
├── wykres_2_porownanie_metryk.png        # MAE, RMSE, and R² bar charts
├── wykres_3_rzeczywiste_vs_przewidywane.png
├── Bohdan_Bosniuk.pdf                    # Full project report (Polish)
└── README.md
