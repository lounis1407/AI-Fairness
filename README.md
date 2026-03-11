# AI Fairness Project - Dutch Census 2001

A comprehensive study on AI Fairness using the Dutch Census 2001 dataset.

## Features
- Full exploratory data analysis (EDA) focused on gender bias.
- Baseline model evaluation using Random Forest.
- Bias mitigation using 3 techniques:
  - **Pre-processing**: Reweighing (AIF360).
  - **In-processing**: Exponentiated Gradient (Fairlearn).
  - **Post-processing**: Threshold Optimizer (Fairlearn).
- Detailed trade-off analysis between performance and fairness.

## Installation
Ensure you have the following packages installed:
```bash
pip install fairlearn aif360 scikit-learn pandas matplotlib seaborn scipy
```

## How to run
1. Run `base.py` for a full script execution.
2. Open `Fairness_BOUHADOUN.ipynb` for an interactive step-by-step analysis.
