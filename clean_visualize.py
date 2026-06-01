from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
REPORT_PATH = REPORT_DIR / "eda_report.md"


def load_dataset() -> pd.DataFrame:
    diabetes = load_diabetes(as_frame=True)
    data = diabetes.frame.rename(columns={"target": "disease_progression"})
    return data


def save_distribution_plots(data: pd.DataFrame) -> None:
    numeric_columns = data.columns.tolist()
    axes = data[numeric_columns].hist(figsize=(14, 10), bins=24, color="#3b82f6", edgecolor="white")

    for axis in axes.flatten():
        axis.set_title(axis.get_title(), fontsize=10)
        axis.tick_params(labelsize=8)

    plt.suptitle("Feature Distributions", fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_distributions.png", dpi=160, bbox_inches="tight")
    plt.close()


def save_correlation_heatmap(correlation: pd.DataFrame) -> None:
    plt.figure(figsize=(11, 8))
    sns.heatmap(
        correlation,
        annot=True,
        cmap="vlag",
        center=0,
        linewidths=0.4,
        fmt=".2f",
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close()


def save_top_feature_plot(target_correlations: pd.Series) -> None:
    top_features = target_correlations.abs().sort_values(ascending=False).head(8).index
    plot_data = (
        target_correlations.loc[top_features]
        .sort_values()
        .rename("correlation")
        .reset_index()
        .rename(columns={"index": "feature"})
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(data=plot_data, x="correlation", y="feature", palette="coolwarm", hue="feature", legend=False)
    plt.axvline(0, color="#111827", linewidth=1)
    plt.title("Top Correlations with Disease Progression")
    plt.xlabel("Pearson correlation")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "top_target_correlations.png", dpi=160, bbox_inches="tight")
    plt.close()


def save_scatter_plots(data: pd.DataFrame, target_correlations: pd.Series) -> None:
    top_features = target_correlations.abs().sort_values(ascending=False).head(4).index.tolist()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for axis, feature in zip(axes.flatten(), top_features):
        sns.regplot(
            data=data,
            x=feature,
            y="disease_progression",
            ax=axis,
            scatter_kws={"alpha": 0.55, "s": 22},
            line_kws={"color": "#ef4444"},
        )
        axis.set_title(f"{feature} vs disease progression")

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "top_feature_scatterplots.png", dpi=160, bbox_inches="tight")
    plt.close()


def calculate_outliers(data: pd.DataFrame) -> pd.Series:
    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return ((data < lower) | (data > upper)).sum().sort_values(ascending=False)


def calculate_model_signals(data: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    feature_data = data.drop(columns="disease_progression")
    target = data["disease_progression"]

    scaled_features = StandardScaler().fit_transform(feature_data)
    linear_model = LinearRegression()
    linear_scores = cross_val_score(linear_model, scaled_features, target, cv=5, scoring="r2")
    linear_model.fit(scaled_features, target)

    forest_model = RandomForestRegressor(n_estimators=400, random_state=42, min_samples_leaf=4)
    forest_scores = cross_val_score(forest_model, feature_data, target, cv=5, scoring="r2")
    forest_model.fit(feature_data, target)

    signals = pd.DataFrame(
        {
            "feature": feature_data.columns,
            "linear_coefficient_abs": abs(linear_model.coef_),
            "random_forest_importance": forest_model.feature_importances_,
        }
    ).sort_values("random_forest_importance", ascending=False)

    return signals, linear_scores.mean(), forest_scores.mean()


def markdown_table(frame: pd.DataFrame, rows: int | None = 10, include_index: bool = True) -> str:
    display = frame.copy()
    if rows is not None:
        display = display.head(rows)

    if include_index:
        display = display.reset_index()
        display = display.rename(columns={"index": "metric"})

    display = display.fillna("")
    headers = [str(column) for column in display.columns]
    separator = ["---"] * len(headers)
    body = [
        [str(value) for value in row]
        for row in display.itertuples(index=False, name=None)
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def write_report(
    data: pd.DataFrame,
    summary: pd.DataFrame,
    missing: pd.Series,
    correlation: pd.DataFrame,
    outliers: pd.Series,
    model_signals: pd.DataFrame,
    linear_r2: float,
    forest_r2: float,
) -> None:
    target_correlations = correlation["disease_progression"].drop("disease_progression").sort_values(ascending=False)
    strongest_positive = target_correlations.head(5)
    weakest_or_negative = target_correlations.sort_values().head(5)

    report = f"""# Exploratory Data Analysis Report

## Dataset Overview

The analysis uses the scikit-learn diabetes dataset, a clean benchmark dataset with {data.shape[0]} rows and {data.shape[1]} columns. The target variable is `disease_progression`, a quantitative measure of disease progression one year after baseline.

## Data Quality

- Rows: {data.shape[0]}
- Columns: {data.shape[1]}
- Duplicate rows: {data.duplicated().sum()}
- Total missing values: {int(missing.sum())}

### Missing Values by Column

{markdown_table(missing.to_frame("missing_values"), rows=None)}

## Statistical Summary

{markdown_table(summary.round(3), rows=len(summary))}

## Correlation Insights

The features most positively correlated with disease progression are:

{markdown_table(strongest_positive.to_frame("correlation").round(3), rows=None)}

The weakest or most negative relationships are:

{markdown_table(weakest_or_negative.to_frame("correlation").round(3), rows=None)}

## Outlier Review

Outliers were estimated using the 1.5x IQR rule. The columns with the most potential outliers are:

{markdown_table(outliers.to_frame("iqr_outlier_count"), rows=10)}

## Key Influencing Factors

Two simple model-based signals were used to compare feature influence:

- Standardized linear regression coefficients show features with strong linear contribution.
- Random forest feature importance captures non-linear split usefulness.

Cross-validated R2:

- Linear regression: {linear_r2:.3f}
- Random forest: {forest_r2:.3f}

Top model signals:

{markdown_table(model_signals.round(4), rows=10, include_index=False)}

## Visualizations

- `reports/figures/feature_distributions.png`
- `reports/figures/correlation_heatmap.png`
- `reports/figures/top_target_correlations.png`
- `reports/figures/top_feature_scatterplots.png`

## Main Findings

1. Body mass index (`bmi`) has the clearest positive relationship with disease progression.
2. Blood serum variables, especially `s5` and `s4`, are also strongly associated with the target.
3. `s3` shows one of the strongest negative correlations, suggesting higher values tend to align with lower disease progression in this dataset.
4. The dataset is complete, with no missing values, making it suitable for direct exploratory analysis.
5. The modest cross-validated R2 values show that the relationships are meaningful but not fully explanatory; additional clinical, demographic, or behavioral variables would likely improve prediction.

## Recommendations

1. Prioritize `bmi`, `s5`, `s4`, and `s3` for deeper investigation.
2. Validate these relationships with domain expertise before treating them as causal.
3. Use additional patient history and lifestyle variables if the project expands into prediction or decision support.
"""

    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    data = load_dataset()
    summary = data.describe().T
    missing = data.isna().sum()
    correlation = data.corr(numeric_only=True)
    target_correlations = correlation["disease_progression"].drop("disease_progression")
    outliers = calculate_outliers(data)
    model_signals, linear_r2, forest_r2 = calculate_model_signals(data)

    save_distribution_plots(data)
    save_correlation_heatmap(correlation)
    save_top_feature_plot(target_correlations)
    save_scatter_plots(data, target_correlations)
    write_report(data, summary, missing, correlation, outliers, model_signals, linear_r2, forest_r2)

    print(f"EDA complete. Report written to: {REPORT_PATH}")
    print(f"Figures written to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
