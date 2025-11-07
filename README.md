# Assignment 8 – Matplotlib

This project creates six Matplotlib visualizations to explore two datasets that were provided in INFO-B 211:

- **Fisher's Iris** (via `sklearn.datasets.load_iris`) to practice multi-class comparisons.
- **Loan portfolio** (`data/loan_portfolio.csv`, derived from the Kaggle dataset shared in class) to search for real-world trends.

All figures are saved to `figures/` so they can be reviewed without running a notebook.

## Repository layout

- `src/visualizations.py` – pure-Python script that loads both datasets, cleans the fields, and saves all six charts.
- `data/loan_portfolio.csv` – raw loan data (32,586 records).
- `figures/*.png` – exported plots for submission.
- `AI_LOG.md` – transcript documenting how generative AI was used, per the course policy.

## Requirements & setup

1. **Python**: Use Python 3.11 (the pre-installed 3.12 build segfaults with pandas/matplotlib on this Mac).
2. **Dependencies**: Install the plotting stack once.

   ```bash
   python3.11 -m pip install --user pandas matplotlib seaborn scikit-learn
   ```

3. (Optional) Silence Matplotlib cache warnings by pointing `MPLCONFIGDIR` to a writable folder:

   ```bash
   export MPLCONFIGDIR="$(pwd)/.matplotlib_cache"
   ```

## Running the script

```bash
python3.11 src/visualizations.py
```

The command will regenerate all `.png` files inside `figures/`. Feel free to delete the folder before running if you want to ensure only fresh images exist.

## What each visualization shows

### Iris dataset (3 charts)

1. **`iris_sepal_vs_petal.png`** – Bubble scatter comparing sepal length vs. petal length. Setosa forms a tight, isolated cluster, showing why it is trivial to separate from the other two classes.
2. **`iris_feature_boxplots.png`** – Box plots of the four features by species. Virginica has the largest petal measurements, while Versicolor sits between Virginica and Setosa in nearly every feature.
3. **`iris_mean_measurements.png`** – Grouped bar chart of mean feature values. Highlights that only sepal width overlaps strongly; every other mean cleanly separates the classes.

### Loan dataset (3 charts)

1. **`loan_status_by_intent.png`** – Stacked bars of default share by loan intent. Debt consolidation loans default ~30% of the time, followed by medical (~25%) and home improvement (~24%). Education and venture loans default the least (<16%).
2. **`loan_income_vs_amount.png`** – Scatter of requested amount vs. annual income colored by status. Defaults concentrate where borrowers request £30k–£40k on incomes below £60k and where the loan-to-income ratio exceeds ~0.2. Applicants with stronger credit histories (larger markers) cluster in the "On Track" group.
3. **`loan_interest_rate_by_grade.png`** – Box plots of interest rates per loan grade. The medians rise steadily from grade A (~8.6%) to E (~19%), with grade E also showing the widest spread, reinforcing that grade captures pricing risk.

### Loan-analysis summary

Across all three charts, the main story is that **purpose, affordability, and assigned risk grade** jointly explain outcomes:

- Loans meant for debt consolidation and medical expenses default more often, implying those intents attract already-stressed borrowers.
- Borrowers requesting amounts above ~20% of their annual income are far likelier to default (median loan-to-income is 0.23 for defaulters vs. 0.13 for on-time payers).
- The lender prices that risk correctly: each downgrade in `loan_grade` adds roughly 2–3 percentage points to the average APR.

These insights can guide outreach (e.g., stricter screening on consolidation loans) or help craft follow-up dashboards.

## Limitations & notes

- The loan CSV already arrived anonymized; we assume currency values are GBP and keep them as-is.
- Only lightweight cleaning (currency stripping, numeric conversion, NA handling) is performed. Additional feature engineering could sharpen the insights.
- Figures run headless using Matplotlib's `Agg` backend, so no GUI is required.
- See `AI_LOG.md` for the generative-AI transcript required by the assignment rubric.
