# Credit Card Fraud Detection Using Random Forest

## Project Overview

This project applies supervised machine learning to identify fraudulent credit card transactions using historical transaction data. It explores a highly imbalanced dataset, analyzes transaction characteristics, trains a Random Forest classifier, and evaluates its ability to distinguish fraudulent transactions from legitimate ones.

The main objective is to detect fraud while minimizing false alarms, rather than relying on classification accuracy alone.

## Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), containing 284,807 transactions and 31 columns.

| Feature | Description |
| --- | --- |
| `Time` | Seconds elapsed since the first recorded transaction |
| `V1`–`V28` | Anonymized numerical features obtained through Principal Component Analysis (PCA) |
| `Amount` | Transaction amount |
| `Class` | Target variable: 0 = legitimate, 1 = fraudulent |

### Class Distribution

| Transaction type | Count | Percentage |
| --- | ---: | ---: |
| Legitimate | 284,315 | 99.827% |
| Fraudulent | 492 | 0.173% |
| Total | 284,807 | 100% |

The fraud-to-legitimate transaction ratio is approximately 0.0017305. This severe class imbalance makes fraud detection challenging: a classifier that labels every transaction as legitimate would already achieve approximately 99.83% accuracy.

## Technologies

- Python
- NumPy and pandas — numerical operations and data exploration
- Matplotlib and Seaborn — data visualization
- Scikit-learn — model training and evaluation
- Jupyter Notebook / Google Colab — development environment

## Methodology

### 1. Exploratory Data Analysis (EDA)

- Load `creditcard.csv` and inspect its dimensions, first records and descriptive statistics.
- Separate fraudulent and legitimate transactions to examine class imbalance.
- Compare transaction amount distributions between the two classes.
- Visualize feature correlations using a heatmap.

Selected findings from the notebook:

| Amount statistic | Legitimate | Fraudulent |
| --- | ---: | ---: |
| Mean | 88.29 | 122.21 |
| Median | 22.00 | 9.25 |
| Maximum | 25,691.16 | 2,125.87 |

Although fraudulent transactions have a higher mean amount, their median is lower. Transaction amount alone is therefore not a reliable indicator of fraud. The correlation analysis also identifies negative relationships between `Amount` and features such as `V2` and `V5`.

### 2. Data Preparation

The `Class` column is separated from the 30 predictor features. The dataset is divided into 80% training and 20% testing data using `random_state=42`.

```python
X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

The current implementation retains the original class distribution and does not apply resampling, class weighting or additional feature scaling.

### 3. Model Training

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees. It can capture nonlinear relationships between features, making it a useful baseline for this classification task.

```python
from sklearn.ensemble import RandomForestClassifier

rfc = RandomForestClassifier()
rfc.fit(X_train, y_train)
y_pred = rfc.predict(X_test)
```

The classifier uses default hyperparameters.

### 4. Model Evaluation

The model is assessed on the held-out test set using accuracy, precision, recall, F1-score, Matthews correlation coefficient (MCC) and a confusion matrix.

## Results

The following results are taken from the saved output of the project notebook, not from the reference tutorial.

| Metric | Score | Interpretation |
| --- | ---: | --- |
| Accuracy | 99.96% | Overall proportion of correct predictions |
| Precision | 98.67% | Proportion of predicted fraud cases that are actual fraud |
| Recall | 75.51% | Proportion of actual fraud cases successfully detected |
| F1-score | 85.55% | Harmonic mean of precision and recall |
| MCC | 0.8630 | Correlation between actual and predicted classes, accounting for all confusion matrix categories |

### Confusion Matrix

The following counts are consistent with the notebook's reported metrics and test-set size.

| Actual / Predicted | Legitimate | Fraudulent |
| --- | ---: | ---: |
| Legitimate | 56,863 | 1 |
| Fraudulent | 24 | 74 |

The model correctly identifies 74 of 98 fraudulent transactions while incorrectly flagging only one legitimate transaction. However, 24 fraudulent transactions remain undetected, corresponding to a false-negative rate of 24.49%.

High precision is valuable for limiting unnecessary fraud investigations, but improving recall remains important to reduce missed fraud. MCC and F1-score provide more informative complementary measures than accuracy alone in this imbalanced setting.

**Reproducibility:** The train/test split has a fixed random seed, but the Random Forest classifier does not. Results may therefore vary slightly between runs.

## Predicting a New Transaction

The notebook includes a manual prediction example. The trained model expects 30 input values in the original feature order: `Time`, `V1` through `V28`, and `Amount`.

```python
new_transaction = [[
    1000,
    -1.44, -0.09, 2.53, 1.77,
    -0.77, 0.46, 0.23, 0.09,
    0.36, 0.09, -0.55, -0.61,
    -0.99, -0.31, 1.46, -0.47,
    0.21, 0.03, 0.70, 0.25,
    -0.01, 0.27, -0.11, 0.06,
    0.17, -0.18, 0.73, -0.02,
    150.00
]]

# Preserve the feature names used during training.
transaction_df = pd.DataFrame(new_transaction, columns=X.columns)
prediction = rfc.predict(transaction_df)

print("fraudulent transaction" if prediction[0] == 1
      else "normal transaction")
```

Recorded notebook output:

```text
normal transaction
```

The DataFrame wrapper above is a small improvement over the notebook's list-based prediction: it avoids Scikit-learn's feature-name warning. The example uses illustrative PCA values, not a verified real transaction. Real-world inference would require input features produced by the same original transformation.

## Getting Started

1. Download this repository or clone it from GitHub.
2. Download `creditcard.csv` from the [dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
3. Install the required libraries:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

4. Open `Credit_Card_Fraud_Detection.ipynb` in Jupyter Notebook or Google Colab.
5. In Google Colab, upload the dataset to `/content/creditcard.csv`. For local execution, place the CSV beside the notebook and change the loading line to:

   ```python
   data = pd.read_csv("creditcard.csv")
   ```

6. Run the notebook cells sequentially to explore the data, train the model, evaluate performance and predict a new transaction.

## Repository Structure

```text
.
├── Credit_Card_Fraud_Detection.ipynb
├── README.md
└── creditcard.csv  # Download separately
```

The dataset is not required to be committed to GitHub; download it separately before running the notebook.

## Limitations and Future Improvements

This project is a baseline experiment, not a production-ready fraud detection system. Potential improvements include:

- Use class weighting or training-only resampling to address class imbalance.
- Apply stratified splitting and cross-validation for more robust evaluation.
- Tune Random Forest hyperparameters and set a fixed model random seed.
- Evaluate precision-recall curves and average precision, and tune the decision threshold using validation data.
- Compare Random Forest with Logistic Regression and gradient boosting models.
- Evaluate the trade-off between missed fraud and false alarms using business costs.
- Test on chronologically separated or newer transactions before considering deployment.

These improvements are proposed extensions and are not implemented in the current notebook.

## References and Acknowledgments

- [GeeksforGeeks — Credit Card Fraud Detection - ML](https://www.geeksforgeeks.org/machine-learning/ml-credit-card-fraud-detection/): reference tutorial for the exploratory analysis and Random Forest workflow.
- [Kaggle — Credit Card Fraud Detection (MLG-ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): dataset source.

The notebook follows the reference tutorial's general methodology and includes its own recorded model evaluation and an additional manual transaction prediction example.
