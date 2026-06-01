# Exploratory Data Analysis Report

## Dataset Overview

The analysis uses the scikit-learn diabetes dataset, a clean benchmark dataset with 442 rows and 11 columns. The target variable is `disease_progression`, a quantitative measure of disease progression one year after baseline.

## Data Quality

- Rows: 442
- Columns: 11
- Duplicate rows: 0
- Total missing values: 0

### Missing Values by Column

| metric | missing_values |
| --- | --- |
| age | 0 |
| sex | 0 |
| bmi | 0 |
| bp | 0 |
| s1 | 0 |
| s2 | 0 |
| s3 | 0 |
| s4 | 0 |
| s5 | 0 |
| s6 | 0 |
| disease_progression | 0 |

## Statistical Summary

| metric | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age | 442.0 | -0.0 | 0.048 | -0.107 | -0.037 | 0.005 | 0.038 | 0.111 |
| sex | 442.0 | 0.0 | 0.048 | -0.045 | -0.045 | -0.045 | 0.051 | 0.051 |
| bmi | 442.0 | -0.0 | 0.048 | -0.09 | -0.034 | -0.007 | 0.031 | 0.171 |
| bp | 442.0 | -0.0 | 0.048 | -0.112 | -0.037 | -0.006 | 0.036 | 0.132 |
| s1 | 442.0 | -0.0 | 0.048 | -0.127 | -0.034 | -0.004 | 0.028 | 0.154 |
| s2 | 442.0 | 0.0 | 0.048 | -0.116 | -0.03 | -0.004 | 0.03 | 0.199 |
| s3 | 442.0 | -0.0 | 0.048 | -0.102 | -0.035 | -0.007 | 0.029 | 0.181 |
| s4 | 442.0 | -0.0 | 0.048 | -0.076 | -0.039 | -0.003 | 0.034 | 0.185 |
| s5 | 442.0 | 0.0 | 0.048 | -0.126 | -0.033 | -0.002 | 0.032 | 0.134 |
| s6 | 442.0 | 0.0 | 0.048 | -0.138 | -0.033 | -0.001 | 0.028 | 0.136 |
| disease_progression | 442.0 | 152.133 | 77.093 | 25.0 | 87.0 | 140.5 | 211.5 | 346.0 |

## Correlation Insights

The features most positively correlated with disease progression are:

| metric | correlation |
| --- | --- |
| bmi | 0.586 |
| s5 | 0.566 |
| bp | 0.441 |
| s4 | 0.43 |
| s6 | 0.382 |

The weakest or most negative relationships are:

| metric | correlation |
| --- | --- |
| s3 | -0.395 |
| sex | 0.043 |
| s2 | 0.174 |
| age | 0.188 |
| s1 | 0.212 |

## Outlier Review

Outliers were estimated using the 1.5x IQR rule. The columns with the most potential outliers are:

| metric | iqr_outlier_count |
| --- | --- |
| s6 | 9 |
| s1 | 8 |
| s3 | 7 |
| s2 | 7 |
| s5 | 4 |
| bmi | 3 |
| s4 | 2 |
| sex | 0 |
| age | 0 |
| bp | 0 |

## Key Influencing Factors

Two simple model-based signals were used to compare feature influence:

- Standardized linear regression coefficients show features with strong linear contribution.
- Random forest feature importance captures non-linear split usefulness.

Cross-validated R2:

- Linear regression: 0.482
- Random forest: 0.440

Top model signals:

| feature | linear_coefficient_abs | random_forest_importance |
| --- | --- | --- |
| s5 | 35.7344 | 0.3519 |
| bmi | 24.7265 | 0.3032 |
| bp | 15.4294 | 0.0879 |
| s6 | 3.2167 | 0.062 |
| s3 | 4.8061 | 0.045 |
| s2 | 22.6762 | 0.0444 |
| age | 0.4761 | 0.0442 |
| s1 | 37.68 | 0.0337 |
| s4 | 8.422 | 0.0158 |
| sex | 11.4069 | 0.0117 |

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
