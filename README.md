# Telecom Customer Churn Analysis and Prediction

An end-to-end exploratory analysis and baseline machine-learning project for understanding which customers may leave a telecommunications provider. It uses the IBM Telco Customer Churn sample dataset and compares three classifiers with a consistent preprocessing pipeline.

## Project overview

The analysis covers customer demographics, subscribed services, account details, and billing. It emphasizes within-group churn rates, tenure and charge distributions, cohort comparisons, model ranking, threshold trade-offs, and feature importance.

## Repository contents

| Path | Description |
| --- | --- |
| `Customer_Churn_Prediction_By_IstiakAhmed_khan.ipynb` | Self-contained notebook with the analysis code, visualizations, and model evaluation in separate cells. |
| `customer_churn_prediction_by_istiakahmed_khan.py` | Standalone Python version of the notebook analysis, with profiling, visualizations, model comparison, and saved outputs. |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset used by the analysis. |
| `reports/` | Generated figures and CSV summaries (created when the script runs). |
| `Customer Churn Prediction By IstiakAhmed khan - Colab.pdf` | Original PDF export. |
| `LICENSE` | MIT license for the project's original code and documentation. |

## Dataset

The CSV contains one row per customer and fields covering customer profile, phone and internet services, contract, payment method, tenure, monthly charges, total charges, and `Churn`. The dataset is also available from [Kaggle's Telco Customer Churn dataset page](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The dataset is third-party material and is not relicensed by this repository's MIT license. Check its source for applicable terms before redistributing it.

## Requirements

Use Python 3.9 or newer. The analysis uses `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`; install Jupyter as well to use the notebook.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn
```

## Run the analysis

From the repository root, run:

```bash
python customer_churn_prediction_by_istiakahmed_khan.py
```

By default, the script reads the included CSV and writes figures and summary tables to `reports/`. Use a different data file or output location with:

```bash
python customer_churn_prediction_by_istiakahmed_khan.py --data path/to/customers.csv --output-dir path/to/results
```

Add `--show` to display figures interactively as they are created. To use the notebook, launch Jupyter from the repository root, open `Customer_Churn_Prediction_By_IstiakAhmed_khan.ipynb`, and run its cells in order. The notebook contains its own analysis code; set `data_path` in the data-loading cell if your CSV is in a different location, including when using Colab.

## Analysis workflow and outputs

1. Validate required columns, convert `TotalCharges` to numeric, and summarize missing values and churn prevalence.
2. Compare churn rates within contract, billing, service, and customer groups. Explore tenure and charge distributions, tenure/contract cohorts, and numeric correlations.
3. Create stratified training, validation, and test sets. Fit imputation, scaling, and one-hot encoding inside each model pipeline using training data only.
4. Select a model on validation PR-AUC and report ROC-AUC, PR-AUC, balanced accuracy, precision, recall, and F1 on the reserved test set.
5. Explore threshold trade-offs on validation data, then evaluate the selected threshold and permutation importance on the test set.

The script generates nine figures in `reports/`:

1. Overall churn counts and share.
2. Churn rate within contract, payment, internet, support, and customer groups.
3. Tenure, monthly-charge, and total-charge distributions by churn, plus tenure versus monthly charges.
4. Churn-rate heatmap by tenure cohort and contract.
5. Spearman correlation between numeric features.
6. ROC and precision–recall curves for model comparison.
7. Validation precision, recall, and F1 across probability thresholds.
8. Test-set confusion matrix at the selected validation threshold.
9. Test-set permutation importance for the selected model.

The accompanying tables and summaries are:

| Output | Contents |
| --- | --- |
| `analysis_findings.txt` | Overall churn, churned-versus-retained tenure and charge summaries, and the highest-rate segments with at least 50 customers. |
| `data_profile.csv` | Column types, missing-value counts and percentages, and distinct-value counts. |
| `churn_summary.csv` | Customer count and share for each churn outcome. |
| `segment_churn_rates.csv` | Group size, churn count, churn rate, and rate relative to the overall customer base for selected features. |
| `model_comparison.csv` | Validation PR-AUC for model selection and test-set classification metrics. |
| `threshold_metrics.csv` | Validation precision, recall, and F1 across decision thresholds. |
| `best_model_classification_report.csv` | Test-set precision, recall, F1, and support at the selected threshold. |
| `permutation_importance.csv` | Test-set average-precision decrease when each original feature is shuffled. |

## Interpretation

Reported metrics describe this dataset and one training/validation/test split; they do not guarantee performance on new customers or providers. Churn is the positive class, so review recall, precision, PR-AUC, and the confusion matrix alongside accuracy. A threshold that catches more churners will usually flag more customers for outreach. The threshold selected to maximize validation F1 is a starting point; assess the business costs before choosing an operating threshold.

Segment differences and feature-importance scores are associations, not causal explanations. Before operational use, validate performance over time, choose a threshold using business costs and a separate validation set, and assess fairness and privacy. This is an educational analysis rather than a production scoring service.

## Author and license

**Md Istiak Ahmed Khan**

The project's original code and documentation are available under the [MIT License](LICENSE). The license does not change the terms that apply to the third-party dataset.
