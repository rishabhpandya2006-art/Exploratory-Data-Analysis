# Exploratory Data Analysis (EDA) Project

This project analyzes the scikit-learn diabetes dataset to uncover statistical patterns, feature relationships, and likely factors influencing disease progression.

## Project Structure

- `src/clean_visualize.py` - Loads the dataset, performs EDA, creates visualizations, and writes a structured report.
- `reports/eda_report.md` - Generated EDA report with summary findings.
- `reports/figures/` - Generated charts.
- `requirements.txt` - Python dependencies.

## How to Run

```powershell
pip install -r requirements.txt
python src/clean_visualize.py
```

## Key EDA Questions

1. What are the distributions and summary statistics for each variable?
2. Which features are most correlated with diabetes progression?
3. Are there notable outliers or skewed variables?
4. Which feature groups appear most influential based on correlation and simple modeling?
