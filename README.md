# Telecom Customer Churn Prediction

An exploratory data analysis and machine-learning project for identifying customers who may leave a telecommunications provider. The project uses the IBM Telco Customer Churn sample dataset and compares several classification models, including a soft-voting ensemble.

> **Project format:** This is a Jupyter/Google Colab notebook project.

## Project overview

Customer churn happens when a customer stops using a company's products or services. Predicting churn can help a telecom provider understand which customer groups may need attention and prioritize retention efforts.

This project explores customer demographics, subscribed services, account details, and billing information. It then prepares the data, trains multiple classifiers, and evaluates their predictions against a held-out test set.

### Questions explored

- What proportion of customers churn?
- How does churn vary with contract type, payment method, internet service, and other features?
- How are tenure and monthly or total charges associated with churn?
- How do several classification models compare on this dataset?

## Repository contents

| Path | Description |
| --- | --- |
| `Customer_Churn_Prediction_By_IstiakAhmed_khan.ipynb` | Main notebook with exploratory analysis, visualizations, preprocessing, model training, and evaluation. |
| `customer_churn_prediction_by_istiakahmed_khan.py` | Python export of the notebook. It contains notebook-specific syntax and paths, so the `.ipynb` file is the recommended way to run the project. |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset used by the analysis. |
| `Customer Churn Prediction By IstiakAhmed khan - Colab.pdf` | PDF export of the project. |
| `LICENSE` | MIT license for the project's original code and documentation. |

## Dataset

The CSV contains one row per customer and fields covering:

- **Customer profile:** gender, senior-citizen status, partner, and dependents.
- **Services:** phone service, multiple lines, internet service, online security, online backup, device protection, tech support, and streaming services.
- **Account:** tenure, contract, paperless billing, payment method, monthly charges, and total charges.
- **Outcome:** `Churn`, indicating whether the customer left.

The dataset is also available from [Kaggle's Telco Customer Churn dataset page](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The dataset is third-party material and is not relicensed by this repository's MIT license. Check its source for applicable terms before redistributing it.

## Requirements

Use Python 3.9 or newer. The notebook imports the following third-party packages:

- `pandas`, `numpy`
- `matplotlib`, `seaborn`, `missingno`
- `plotly`
- `scikit-learn`
- `xgboost`, `catboost`
- `kagglehub` (used by the notebook's optional Kaggle download cell)

### Set up a local environment

From the project directory, create and activate a virtual environment, then install the packages:

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install Jupyter and the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install jupyter pandas numpy matplotlib seaborn missingno plotly scikit-learn xgboost catboost kagglehub
```

## Run the notebook

### Google Colab

1. Open `Customer_Churn_Prediction_By_IstiakAhmed_khan.ipynb` in Google Colab.
2. Upload `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` to the Colab session, or make the dataset available at `/content/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
3. Run the notebook cells in order. The notebook includes a cell that installs CatBoost; the first Kaggle download cell is optional when using the included CSV.

### Local Jupyter

1. Start Jupyter from the project directory:

   ```bash
   jupyter notebook
   ```

2. Open `Customer_Churn_Prediction_By_IstiakAhmed_khan.ipynb`.
3. Update the notebook's CSV path to the local dataset, for example:

   ```python
   df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
   ```

4. If you are not downloading the dataset through Kaggle, skip the notebook's `kagglehub` download cell. Run the remaining cells in order.

The `.py` file is a notebook export rather than a standalone command-line program: it contains notebook-specific syntax and a Colab-specific data path. Use the notebook for the intended workflow.

## Analysis and modeling workflow

The notebook broadly follows these steps:

1. Load and inspect the customer data.
2. Explore missing values and convert `TotalCharges` to a numeric type.
3. Remove the customer identifier and handle records with zero tenure / blank total charges.
4. Visualize churn across customer, service, and billing categories.
5. Encode categorical columns and split the data into training and test sets using a 70/30 split, stratified by churn, with `random_state=40`.
6. Scale numeric features and train classifiers.
7. Evaluate predictions using accuracy, classification reports, confusion matrices, and ROC curves where shown.

The notebook evaluates K-nearest neighbors, support vector machine, random forest, logistic regression, decision tree, AdaBoost, gradient boosting, and a soft-voting classifier combining gradient boosting, logistic regression, and AdaBoost.

## Notes on results and interpretation

The notebook's reported metrics describe this particular dataset and train/test split; they are not a guarantee of performance on new customers or other telecom providers. Churn is the positive class of interest, so review recall, precision, and the confusion matrix alongside accuracy—especially when considering how missed churners and unnecessary retention outreach affect the business.

This is an educational analysis rather than a production scoring service. Before using a model operationally, validate the preprocessing and model pipeline on appropriately separated data, tune the decision threshold for the business objective, and assess fairness, privacy, and performance over time. In particular, fit preprocessing steps only on training data to avoid leaking information from the test set.

## Author

**Md Istiak Ahmed Khan**

## License

The project's original code and documentation are available under the [MIT License](LICENSE). The license does not change the terms that apply to the third-party dataset.
