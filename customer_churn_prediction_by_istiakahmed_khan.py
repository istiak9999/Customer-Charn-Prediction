# Standalone Python version of the self-contained Colab notebook.
# Run from the project root with: python customer_churn_prediction_by_istiakahmed_khan.py
"""End-to-end exploratory analysis and baseline modeling for Telco churn.

Run from the project root:
    python customer_churn_prediction_by_istiakahmed_khan.py

Figures and analysis tables are written to ``reports/``. Use ``--show`` to
display figures interactively. All findings are computed from the input CSV;
no customer counts or chart values are hard-coded.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier


RANDOM_STATE = 42
TARGET = "Churn"
NUMERIC_CANDIDATES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_CANDIDATES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
PALETTE = {"No": "#2a9d8f", "Yes": "#e76f51"}
sns.set_theme(style="whitegrid", context="notebook", palette="deep")

def load_data(path: Path) -> pd.DataFrame:
    """Read and validate the source data, keeping the customer ID out of X."""
    data = pd.read_csv(path)
    required = {TARGET, "customerID", *NUMERIC_CANDIDATES}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"The input CSV is missing required columns: {sorted(missing)}")

    data = data.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data[TARGET] = data[TARGET].astype("string").str.strip()
    data = data[data[TARGET].isin(["Yes", "No"])].copy()
    # The source has blank TotalCharges for zero-tenure accounts. Preserve those
    # records and let the training-only imputer handle the missing value.
    data["SeniorCitizen"] = data["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(
        data["SeniorCitizen"].astype("string")
    )
    return data.reset_index(drop=True)


def save_figure(fig: plt.Figure, output_dir: Path, name: str, show: bool) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def profile_data(data: pd.DataFrame, output_dir: Path) -> None:
    """Write a compact, reproducible data quality and target profile."""
    profile = pd.DataFrame({
        "dtype": data.dtypes.astype(str),
        "missing_count": data.isna().sum(),
        "missing_percent": (data.isna().mean() * 100).round(2),
        "unique_values": data.nunique(dropna=False),
    })
    profile.to_csv(output_dir / "data_profile.csv")
    target = data[TARGET].value_counts().rename_axis(TARGET).to_frame("customers")
    target["share_percent"] = (target["customers"] / len(data) * 100).round(2)
    target.to_csv(output_dir / "churn_summary.csv")
    print(f"Customers: {len(data):,} | churn rate: {(data[TARGET] == 'Yes').mean():.1%}")
    print(f"Missing TotalCharges: {data['TotalCharges'].isna().sum():,}")
    print("Target counts:\n", target)

def categorical_churn_chart(data: pd.DataFrame, columns: list[str], output_dir: Path,
                            show: bool, filename: str, title: str) -> None:
    """Plot churn rates (within category) so different group sizes are comparable."""
    available = [c for c in columns if c in data.columns]
    rows = int(np.ceil(len(available) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(15, max(4, rows * 4.2)))
    axes = np.asarray(axes).reshape(-1)
    for ax, column in zip(axes, available):
        rates = (data.groupby(column, dropna=False)[TARGET]
                 .apply(lambda s: (s == "Yes").mean()).sort_values(ascending=False))
        sns.barplot(x=rates.index.astype(str), y=rates.values, ax=ax, color="#457b9d")
        ax.set(title=f"Churn rate by {column}", xlabel="", ylabel="Customers who churned")
        ax.set_ylim(0, min(1, max(0.35, float(rates.max()) * 1.18)))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.tick_params(axis="x", rotation=25)
        for patch, value in zip(ax.patches, rates.values):
            ax.annotate(f"{value:.1%}", (patch.get_x() + patch.get_width()/2, value),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 3),
                        textcoords="offset points")
    for ax in axes[len(available):]:
        ax.remove()
    fig.suptitle(title, fontsize=16, y=1.01)
    save_figure(fig, output_dir, filename, show)


def exploratory_analysis(data: pd.DataFrame, output_dir: Path, show: bool) -> None:
    """Create visual analysis of outcome, customer tenure, services and charges."""
    # Overall outcome and composition
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = data[TARGET].value_counts().reindex(["No", "Yes"])
    axes[0].bar(counts.index, counts.values, color=[PALETTE["No"], PALETTE["Yes"]])
    axes[0].set(title="Customer counts", ylabel="Customers", xlabel="Churn")
    axes[1].pie(counts.values, labels=[f"Stayed ({counts['No']:,})", f"Churned ({counts['Yes']:,})"],
                autopct="%1.1f%%", startangle=90, colors=[PALETTE["No"], PALETTE["Yes"]],
                wedgeprops={"width": .42, "edgecolor": "white"})
    axes[1].set_title("Overall churn share")
    save_figure(fig, output_dir, "01_churn_overview", show)

    categorical_churn_chart(data, [
        "Contract", "PaymentMethod", "InternetService", "OnlineSecurity", "TechSupport",
        "PaperlessBilling", "SeniorCitizen", "Dependents", "Partner",
    ], output_dir, show, "02_churn_rates_by_category", "Churn rate within each customer group")

    # Continuous distributions and interactions
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(data=data, x="tenure", hue=TARGET, bins=30, stat="density",
                 common_norm=False, element="step", fill=False, palette=PALETTE, ax=axes[0, 0])
    axes[0, 0].set(title="Tenure distribution by outcome", xlabel="Tenure (months)")
    sns.boxplot(data=data, x=TARGET, y="MonthlyCharges",
                palette=[PALETTE["No"], PALETTE["Yes"]], ax=axes[0, 1])
    axes[0, 1].set(title="Monthly charges by outcome", xlabel="Churn", ylabel="Monthly charges")
    sns.boxplot(data=data, x=TARGET, y="TotalCharges",
                palette=[PALETTE["No"], PALETTE["Yes"]], showfliers=False, ax=axes[1, 0])
    axes[1, 0].set(title="Total charges by outcome", xlabel="Churn", ylabel="Total charges")
    sns.scatterplot(data=data.sample(min(1800, len(data)), random_state=RANDOM_STATE),
                    x="tenure", y="MonthlyCharges", hue=TARGET, alpha=.45, s=22,
                    palette=PALETTE, ax=axes[1, 1])
    axes[1, 1].set(title="Tenure and monthly charges", xlabel="Tenure (months)", ylabel="Monthly charges")
    save_figure(fig, output_dir, "03_customer_and_charge_distributions", show)

    # Churn by tenure cohort and contract: each tile is a rate, not a raw count.
    cohort = data.copy()
    cohort["TenureGroup"] = pd.cut(cohort["tenure"],
                                   bins=[-1, 6, 12, 24, 48, 72],
                                   labels=["0â€“6", "7â€“12", "13â€“24", "25â€“48", "49â€“72"])
    pivot = cohort.pivot_table(index="TenureGroup", columns="Contract", values=TARGET,
                               aggfunc=lambda s: (s == "Yes").mean(), observed=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(pivot, annot=True, fmt=".0%", cmap="YlOrRd", vmin=0, vmax=1,
                linewidths=.5, cbar_kws={"label": "Churn rate"}, ax=ax)
    ax.set(title="Churn rate by tenure cohort and contract", xlabel="Contract", ylabel="Tenure (months)")
    save_figure(fig, output_dir, "04_tenure_contract_heatmap", show)

    # Numeric correlation is limited to numeric variables; categorical variables
    # are deliberately excluded rather than assigned arbitrary integer codes.
    numeric = [c for c in NUMERIC_CANDIDATES if c in data]
    corr = data[numeric].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=ax)
    ax.set_title("Spearman relationships among numeric features")
    save_figure(fig, output_dir, "05_numeric_spearman_correlation", show)

    # Group profiles include volume, churn rate, and relative risk vs the full base.
    lift_rows = []
    baseline = (data[TARGET] == "Yes").mean()
    for col in ["Contract", "PaymentMethod", "InternetService", "OnlineSecurity", "TechSupport"]:
        if col not in data:
            continue
        summary = data.groupby(col, dropna=False)[TARGET].agg(
            customers="size", churned=lambda s: (s == "Yes").sum())
        summary["churn_rate"] = summary["churned"] / summary["customers"]
        summary["rate_vs_baseline"] = summary["churn_rate"] / baseline
        summary.insert(0, "feature", col)
        summary.insert(1, "group", summary.index.astype(str))
        lift_rows.append(summary.reset_index(drop=True))
    if lift_rows:
        pd.concat(lift_rows, ignore_index=True).to_csv(output_dir / "segment_churn_rates.csv", index=False)

    # A short text summary makes the tables easier to interpret and updates
    # automatically when the input dataset changes.
    overall = (data[TARGET] == "Yes").mean()
    churned = data.loc[data[TARGET] == "Yes"]
    stayed = data.loc[data[TARGET] == "No"]
    lines = [
        "DATA-DRIVEN CHURN FINDINGS",
        f"Customers analyzed: {len(data):,}",
        f"Overall churn: {overall:.1%} ({len(churned):,} customers)",
        f"Median tenure â€” churned: {churned['tenure'].median():.1f} months; "
        f"stayed: {stayed['tenure'].median():.1f} months.",
        f"Mean monthly charges â€” churned: {churned['MonthlyCharges'].mean():.2f}; "
        f"stayed: {stayed['MonthlyCharges'].mean():.2f}.",
        "Highest churn-rate segments with at least 50 customers (descriptive, not causal):",
    ]
    segment_rows = []
    for column in ["Contract", "PaymentMethod", "InternetService", "OnlineSecurity", "TechSupport"]:
        if column not in data:
            continue
        grouped = data.groupby(column, dropna=False)[TARGET].agg(
            customers="size", churned=lambda s: (s == "Yes").sum())
        grouped["churn_rate"] = grouped["churned"] / grouped["customers"]
        grouped = grouped[grouped["customers"] >= 50].sort_values("churn_rate", ascending=False)
        if not grouped.empty:
            group_name = str(grouped.index[0])
            segment_rows.append(
                f"- {column} = {group_name}: {grouped.iloc[0]['churn_rate']:.1%} churn "
                f"({int(grouped.iloc[0]['customers']):,} customers; "
                f"{grouped.iloc[0]['churn_rate'] / overall:.2f}Ã— overall rate)."
            )
    lines.extend(segment_rows or ["- No category groups met the minimum size."])
    lines.extend([
        "",
        "Interpretation: group rates describe association in this sample. They do not identify why a customer churned or establish that a service or contract caused churn.",
    ])
    (output_dir / "analysis_findings.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

def model_analysis(data: pd.DataFrame, output_dir: Path, show: bool) -> None:
    """Compare a small set of baselines and report threshold-aware metrics."""
    feature_cols = [c for c in data.columns if c not in {TARGET, "customerID"}]
    numeric = [c for c in NUMERIC_CANDIDATES if c in feature_cols]
    categorical = [c for c in feature_cols if c not in numeric]
    X = data[feature_cols]
    y = (data[TARGET] == "Yes").astype(int)
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X, y, test_size=.25, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_all, y_train_all, test_size=.2, random_state=RANDOM_STATE + 1,
        stratify=y_train_all
    )

    models = {
        "Logistic regression": LogisticRegression(max_iter=1500, class_weight="balanced",
                                                   random_state=RANDOM_STATE),
        "Random forest": RandomForestClassifier(n_estimators=350, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE),
        "Extra trees": ExtraTreesClassifier(n_estimators=350, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
    }
    fitted = {}
    score_rows = []
    probabilities = {}
    validation_probabilities = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", build_preprocessor(numeric, categorical)),
                         ("model", estimator)])
        pipe.fit(X_train, y_train)
        valid_prob = pipe.predict_proba(X_valid)[:, 1]
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= .5).astype(int)
        fitted[name] = pipe
        probabilities[name] = prob
        validation_probabilities[name] = valid_prob
        score_rows.append({
            "model": name,
            "validation_pr_auc": average_precision_score(y_valid, valid_prob),
            "roc_auc": roc_auc_score(y_test, prob),
            "pr_auc": average_precision_score(y_test, prob),
            "balanced_accuracy_at_0_5": balanced_accuracy_score(y_test, pred),
            "precision_at_0_5": precision_score(y_test, pred, zero_division=0),
            "recall_at_0_5": recall_score(y_test, pred, zero_division=0),
            "f1_at_0_5": f1_score(y_test, pred, zero_division=0),
        })
    scores = pd.DataFrame(score_rows).sort_values("validation_pr_auc", ascending=False)
    scores.to_csv(output_dir / "model_comparison.csv", index=False)
    print("\nHoldout model comparison (positive class = churn):\n", scores.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        precision, recall, _ = precision_recall_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ap = average_precision_score(y_test, prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        axes[1].plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    axes[0].set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(y_test.mean(), linestyle="--", color="grey", linewidth=1,
                    label=f"Churn prevalence ({y_test.mean():.1%})")
    axes[1].set(title="Precisionâ€“recall curves", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right")
    save_figure(fig, output_dir, "06_model_roc_and_precision_recall", show)

    best_name = scores.iloc[0]["model"]
    best_model = fitted[best_name]
    best_prob = probabilities[best_name]
    best_valid_prob = validation_probabilities[best_name]
    # Select the model and illustrative threshold on validation data; reserve the
    # test set for the final metrics and confusion matrix.
    thresholds = np.linspace(.1, .9, 81)
    sweep = pd.DataFrame({
        "threshold": thresholds,
        "precision": [precision_score(y_valid, best_valid_prob >= t, zero_division=0) for t in thresholds],
        "recall": [recall_score(y_valid, best_valid_prob >= t, zero_division=0) for t in thresholds],
        "f1": [f1_score(y_valid, best_valid_prob >= t, zero_division=0) for t in thresholds],
    })
    sweep.to_csv(output_dir / "threshold_metrics.csv", index=False)
    selected = float(sweep.loc[sweep["f1"].idxmax(), "threshold"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ["precision", "recall", "f1"]:
        ax.plot(sweep["threshold"], sweep[metric], label=metric.title())
    ax.axvline(selected, color="black", linestyle="--", label=f"Best F1 threshold ({selected:.2f})")
    ax.set(title=f"Validation threshold trade-offs: {best_name}", xlabel="Probability threshold", ylabel="Score", ylim=(0, 1))
    ax.legend()
    save_figure(fig, output_dir, "07_threshold_tradeoff", show)

    prediction = (best_prob >= selected).astype(int)
    cm = confusion_matrix(y_test, prediction, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Churned"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{best_name}: holdout confusion matrix\nthreshold = {selected:.2f}")
    save_figure(fig, output_dir, "08_best_model_confusion_matrix", show)
    report = classification_report(y_test, prediction, target_names=["Stayed", "Churned"],
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(output_dir / "best_model_classification_report.csv")
    print(f"\nValidation-selected model: {best_name}; validation F1 threshold: {selected:.2f}")
    print(classification_report(y_test, prediction, target_names=["Stayed", "Churned"], zero_division=0))

    # Permutation importance is computed against the untouched holdout set and
    # operates on original columns, making the result easier to interpret.
    importance = permutation_importance(best_model, X_test, y_test, scoring="average_precision",
                                        n_repeats=8, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"feature": feature_cols, "importance_mean": importance.importances_mean,
                        "importance_std": importance.importances_std}).sort_values(
                            "importance_mean", ascending=False)
    imp.to_csv(output_dir / "permutation_importance.csv", index=False)
    top = imp.head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#457b9d")
    ax.axvline(0, color="black", linewidth=.8)
    ax.set(title=f"Holdout permutation importance ({best_name})",
           xlabel="Decrease in average precision when shuffled", ylabel="")
    save_figure(fig, output_dir, "09_permutation_importance", show)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
                        help="Path to the Telco churn CSV")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "reports",
                        help="Directory for figures and CSV summaries")
    parser.add_argument("--show", action="store_true", help="Display figures while creating them")
    args = parser.parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"CSV not found: {args.data}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data)
    profile_data(data, args.output_dir)
    exploratory_analysis(data, args.output_dir, args.show)
    model_analysis(data, args.output_dir, args.show)
    print(f"\nAnalysis complete. Outputs saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
