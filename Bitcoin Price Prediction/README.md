# Bitcoin Price Prediction Using Machine Learning

This project explores historical Bitcoin market data and uses supervised machine learning to classify the direction of the next day's closing price.

> **Important:** Despite the project title, this notebook does not predict an exact Bitcoin price. It performs a **binary classification task**: it predicts whether the next day's closing price will be higher than the current day's closing price.

The project is adapted from the [GeeksforGeeks tutorial: Bitcoin Price Prediction using Machine Learning in Python](https://www.geeksforgeeks.org/machine-learning/bitcoin-price-prediction-using-machine-learning-in-python/).

## Project Objective

The objective is to investigate historical Bitcoin price data, engineer useful features, and compare three classification algorithms:

- Logistic Regression
- Support Vector Classifier (SVC) with a polynomial kernel
- XGBoost Classifier

The target variable represents the next day's price direction:

- `1` — the next day's closing price is higher than the current day's closing price.
- `0` — the next day's closing price is not higher than the current day's closing price.

This is an educational machine learning project. Its predictions should not be interpreted as financial advice or as a reliable trading strategy.

## Dataset

The notebook uses historical Bitcoin OHLCV data stored in `bitcoin.csv`.

The dataset contains the following columns:

| Column | Description |
|---|---|
| `Date` | Trading date |
| `Open` | Opening price |
| `High` | Highest price during the day |
| `Low` | Lowest price during the day |
| `Close` | Closing price |
| `Adj Close` | Adjusted closing price |
| `Volume` | Trading volume |

The notebook loads **2,713 rows** and initially has **7 columns**. The `Adj Close` column is removed because its values are identical to `Close` in this dataset.

**Dataset download:** [bitcoin.csv](https://media.geeksforgeeks.org/wp-content/uploads/20240917132611/bitcoin.csv)

The CSV file is not embedded in the notebook. Download it separately and make it available at the path expected by the notebook.

## Project Workflow

### 1. Importing libraries and loading the data

The project uses Python libraries for data manipulation, visualization, preprocessing, and machine learning:

- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost

### 2. Exploratory Data Analysis (EDA)

The notebook explores the dataset through:

- Dataset dimensions and descriptive statistics
- Data types and missing-value checks
- A line plot of Bitcoin's closing price
- Distribution plots and boxplots for OHLC price columns
- Yearly average opening, highest, lowest, and closing prices
- A correlation heatmap

The visual analysis highlights substantial price variation and outliers in Bitcoin's historical prices.

### 3. Data preparation and feature engineering

The notebook extracts `year`, `month`, and `day` from the `Date` column and creates the following additional features:

| Feature | Calculation / meaning |
|---|---|
| `is_quarter_end` | Set to `1` when the month is divisible by 3; otherwise `0` |
| `open_close` | `Open - Close` |
| `low-high` | `Low - High` |
| `target` | `1` if the following day's `Close` is higher than the current day's `Close`; otherwise `0` |

Although the date components and other engineered columns are added to the DataFrame, the models are trained using these **three input features**:

- `open_close`
- `low-high`
- `is_quarter_end`

The input features are standardized with `StandardScaler`.

### 4. Train-validation split

The data is divided into:

- **70% training data**
- **30% validation data**

The split uses `train_test_split` with `random_state=42`.

### 5. Model training

The notebook trains and compares three models:

| Model | Configuration |
|---|---|
| Logistic Regression | Scikit-learn default configuration |
| Support Vector Classifier | Polynomial kernel (`kernel="poly"`, `probability=True`) |
| XGBoost Classifier | `XGBClassifier` with default configuration |

### 6. Model evaluation

The notebook evaluates the models using the **ROC-AUC score** calculated from their predicted probabilities.

The notebook's printed label says `Accuracy`, but the function used is `roc_auc_score`; therefore, the reported values are ROC-AUC scores, not ordinary classification accuracy.

#### Results from the notebook

| Model | Training ROC-AUC | Validation ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.5320 | 0.5118 |
| SVC (Polynomial Kernel) | 0.4659 | 0.4712 |
| XGBoost Classifier | 0.9398 | 0.4722 |

The notebook also displays a confusion matrix for the **Logistic Regression** model on the validation set.

#### Interpretation

- Logistic Regression has the strongest validation ROC-AUC among the three models in this run, at approximately `0.5118`. This is only slightly above the `0.5` reference level associated with random ranking.
- SVC and XGBoost both have validation ROC-AUC scores below `0.5` in this run.
- XGBoost has a much higher training score than validation score, indicating substantial overfitting and weak generalization to the validation data.

These results suggest that the current feature set and modeling approach have limited predictive performance. A higher training score alone does not mean that a model predicts unseen market movements well.

## Technologies Used

- **Python** — programming language
- **Pandas** — data loading and manipulation
- **NumPy** — numerical operations and feature creation
- **Matplotlib** — data visualization
- **Seaborn** — statistical visualization
- **Scikit-learn** — preprocessing, model training, data splitting, and evaluation
- **XGBoost** — gradient-boosting classification

## Installation and Usage

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Install the dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter
```

### 3. Download the dataset

Download [`bitcoin.csv`](https://media.geeksforgeeks.org/wp-content/uploads/20240917132611/bitcoin.csv) and place it in the project directory.

### 4. Open the notebook

```bash
jupyter notebook Bitcoin_Price_Prediction.ipynb
```

Run the notebook cells in order.

**Path note:** The notebook currently reads the dataset from `/content/bitcoin.csv`, which is a common Google Colab path. If you run it locally, change that line to:

```python
df = pd.read_csv("bitcoin.csv")
```

If you use Google Colab, upload `bitcoin.csv` to the session or place it under `/content/bitcoin.csv`.

## Project Structure

```text
.
├── Bitcoin_Price_Prediction.ipynb
├── bitcoin.csv
└── README.md
```

## Notes and Limitations

The README describes the implementation in the supplied notebook. A few methodological points are worth keeping in mind:

1. **This is direction classification, not numerical price forecasting.** The model predicts an up/down label; it does not estimate tomorrow's Bitcoin price.
2. **The split is random rather than chronological.** For a time-dependent financial dataset, a chronological train-validation split or time-series validation would provide a more realistic test of future-period performance.
3. **The scaler is fitted before the train-validation split in the current notebook.** This allows information from the validation feature distribution to influence preprocessing. A stronger implementation would split first and fit the scaler only on the training data, preferably through a Scikit-learn `Pipeline`.
4. **The final row has no following-day closing price.** Because `shift(-1)` produces a missing value for the final row, the current expression assigns that row a target of `0`. It should generally be excluded from model training.
5. **The validation results are weak.** The reported scores do not demonstrate reliable predictive power. More data, carefully designed time-based features, chronological validation, and model tuning would be needed before drawing stronger conclusions.

## Reference

- GeeksforGeeks — [Bitcoin Price Prediction using Machine Learning in Python](https://www.geeksforgeeks.org/machine-learning/bitcoin-price-prediction-using-machine-learning-in-python/)
- Dataset — [bitcoin.csv](https://media.geeksforgeeks.org/wp-content/uploads/20240917132611/bitcoin.csv)

---

*This project is intended for learning and experimentation with exploratory data analysis, feature engineering, and supervised machine learning.*
