"ceci est un fichier d'aide pour le projet d'IA sur l'équité"

# partie 1 : import des bibliothèques
import os
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.postprocessing import (
    CalibratedEqOddsPostprocessing,
    RejectOptionClassification,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["legend.fontsize"] = 11


#partie 2 : chargement des données
def locate_data_dir():
    cwd = Path.cwd().resolve()
    if (cwd / "kdd_census_income_dataset").exists():
        return cwd / "kdd_census_income_dataset"
    if (cwd.parent / "kdd_census_income_dataset").exists():
        return cwd.parent / "kdd_census_income_dataset"
    raise FileNotFoundError("Could not find kdd_census_income_dataset from current working directory.")


DATA_DIR = locate_data_dir()
TRAIN_PATH = DATA_DIR / "adult.data"
TEST_PATH = DATA_DIR / "adult.test"

columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]


def load_adult_files(train_path, test_path):
    train_df = pd.read_csv(train_path, header=None, names=columns, skipinitialspace=True)
    test_df = pd.read_csv(test_path, header=None, names=columns, skipinitialspace=True, skiprows=1)

    for frame in (train_df, test_df):
        frame.replace("?", np.nan, inplace=True)
        frame["income"] = frame["income"].astype(str).str.rstrip(".")
        frame["target"] = (frame["income"] == ">50K").astype(int)

    return train_df, test_df


train_raw, test_raw = load_adult_files(TRAIN_PATH, TEST_PATH)

print(f"Train shape: {train_raw.shape}")
print(f"Test shape : {test_raw.shape}")
print(f"Combined    : {(len(train_raw) + len(test_raw)):,} rows")


# 3.1 : 
missing_report = pd.concat(
    [
        train_raw.isna().sum().rename("train_missing"),
        test_raw.isna().sum().rename("test_missing"),
    ],
    axis=1,
)
missing_report["combined_missing"] = missing_report.sum(axis=1)
missing_report = missing_report.sort_values("combined_missing", ascending=False)
display(missing_report)

plt.figure(figsize=(10, 4))
sns.barplot(
    x=missing_report.index,
    y=missing_report["combined_missing"],
    palette="mako",
)
plt.xticks(rotation=40, ha="right")
plt.title("Missing Values by Feature (Train + Test)")
plt.ylabel("Missing count")
plt.xlabel("Feature")
plt.tight_layout()
plt.show()


# 3.2 : 
full_df = pd.concat([train_raw.assign(split="train"), test_raw.assign(split="test")], ignore_index=True)

overall_positive_rate = full_df["target"].mean()
print(f"Overall positive class rate (>50K): {overall_positive_rate:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(21, 5))

sns.countplot(data=full_df, x="target", hue="split", ax=axes[0], palette="viridis")
axes[0].set_title("Target Distribution by Split")
axes[0].set_xticklabels(["<=50K", ">50K"])
axes[0].set_xlabel("Income class")

sex_rate = full_df.groupby("sex", dropna=False)["target"].mean().sort_values(ascending=False)
sns.barplot(x=sex_rate.index, y=sex_rate.values, ax=axes[1], palette="coolwarm")
axes[1].set_title("P(>50K) by Sex")
axes[1].set_ylabel("Positive outcome rate")
axes[1].set_ylim(0, max(0.5, sex_rate.max() * 1.2))

race_rate = (
    full_df.groupby("race", dropna=False)["target"]
    .mean()
    .sort_values(ascending=False)
)
sns.barplot(y=race_rate.index, x=race_rate.values, ax=axes[2], palette="crest")
axes[2].set_title("P(>50K) by Race")
axes[2].set_xlabel("Positive outcome rate")

plt.tight_layout()
plt.show()


# 3.3 : 
intersection = (
    full_df[full_df["race"].isin(["White", "Black"])]
    .groupby(["sex", "race"])["target"]
    .mean()
    .unstack("race")
)

plt.figure(figsize=(7, 5))
sns.heatmap(
    intersection,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    cbar_kws={"label": "P(>50K)"},
)
plt.title("Intersectional Positive Outcome Rates (Sex x Race)")
plt.xlabel("Race")
plt.ylabel("Sex")
plt.tight_layout()
plt.show()


# 4 : modelling strategy
train_df = train_raw.copy()
test_df = test_raw.copy()

X_train_full = train_df.drop(columns=["income", "target"])
y_train_full = train_df["target"].to_numpy()

X_test = test_df.drop(columns=["income", "target"])
y_test = test_df["target"].to_numpy()

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y_train_full,
)

numeric_features = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
categorical_features = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]


def make_preprocessor():
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features),
        ]
    )


def make_logistic_pipeline():
    return Pipeline(
        [
            ("preprocessor", make_preprocessor()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )


def make_rf_pipeline():
    return Pipeline(
        [
            ("preprocessor", make_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=20,
                    min_samples_split=10,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


print(f"Train subset: {X_train.shape}, Validation subset: {X_val.shape}, Official test: {X_test.shape}")




# suite
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {
    "roc_auc": "roc_auc",
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
}

candidate_models = {
    "Logistic Regression": make_logistic_pipeline(),
    "Random Forest": make_rf_pipeline(),
}

cv_rows = []
for model_name, model in candidate_models.items():
    cv_result = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    cv_rows.append(
        {
            "Model": model_name,
            "CV ROC-AUC": np.mean(cv_result["test_roc_auc"]),
            "CV F1": np.mean(cv_result["test_f1"]),
            "CV Balanced Acc": np.mean(cv_result["test_balanced_accuracy"]),
            "CV Accuracy": np.mean(cv_result["test_accuracy"]),
        }
    )

cv_table = pd.DataFrame(cv_rows).sort_values("CV ROC-AUC", ascending=False)
display(cv_table.round(4))

#modele
baseline_model = make_rf_pipeline()
baseline_model.fit(X_train, y_train)

y_val_score_base = baseline_model.predict_proba(X_val)[:, 1]
y_val_pred_base = (y_val_score_base >= 0.5).astype(int)

y_test_score_base = baseline_model.predict_proba(X_test)[:, 1]
y_test_pred_base = (y_test_score_base >= 0.5).astype(int)


def perf_row(model_name, y_true, y_pred, y_score):
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Acc": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_score),
    }


baseline_perf = pd.DataFrame([perf_row("Baseline RF", y_test, y_test_pred_base, y_test_score_base)])
display(baseline_perf.round(4))


#
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm = confusion_matrix(y_test, y_test_pred_base)
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    ax=axes[0],
)
axes[0].set_title("Baseline RF - Confusion Matrix")
axes[0].set_xlabel("Predicted label")
axes[0].set_ylabel("True label")
axes[0].set_xticklabels(["<=50K", ">50K"])
axes[0].set_yticklabels(["<=50K", ">50K"], rotation=0)

fpr, tpr, _ = roc_curve(y_test, y_test_score_base)
auc_value = roc_auc_score(y_test, y_test_score_base)
axes[1].plot(fpr, tpr, color="#1f77b4", linewidth=2, label=f"RF (AUC = {auc_value:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.7)
axes[1].set_title("Baseline RF - ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()

#fairness metrics with aif360
def make_binary_dataset(y_true, protected_binary, protected_name):
    df = pd.DataFrame(
        {
            protected_name: np.asarray(protected_binary, dtype=float),
            "label": np.asarray(y_true, dtype=float),
        }
    )
    return BinaryLabelDataset(
        favorable_label=1,
        unfavorable_label=0,
        df=df,
        label_names=["label"],
        protected_attribute_names=[protected_name],
    )


def compute_fairness(y_true, y_pred, protected_binary, protected_name, attribute_label):
    true_ds = make_binary_dataset(y_true, protected_binary, protected_name)
    pred_ds = true_ds.copy(deepcopy=True)
    pred_ds.labels = np.asarray(y_pred).reshape(-1, 1)

    cm = ClassificationMetric(
        true_ds,
        pred_ds,
        privileged_groups=[{protected_name: 1}],
        unprivileged_groups=[{protected_name: 0}],
    )

    protected_binary = np.asarray(protected_binary)
    y_pred = np.asarray(y_pred)
    selection_priv = y_pred[protected_binary == 1].mean()
    selection_unpriv = y_pred[protected_binary == 0].mean()

    return {
        "Attribute": attribute_label,
        "SPD": cm.statistical_parity_difference(),
        "DI": cm.disparate_impact(),
        "EOD": cm.equal_opportunity_difference(),
        "AOD": cm.average_odds_difference(),
        "Theil": cm.theil_index(),
        "Selection Rate Priv": selection_priv,
        "Selection Rate Unpriv": selection_unpriv,
    }


sex_test_binary = (X_test["sex"] == "Male").astype(int).to_numpy()
race_mask = X_test["race"].isin(["White", "Black"]).to_numpy()
race_test_binary = (X_test.loc[race_mask, "race"] == "White").astype(int).to_numpy()

baseline_fairness = pd.DataFrame(
    [
        compute_fairness(
            y_test,
            y_test_pred_base,
            sex_test_binary,
            "sex_code",
            "Sex (Female vs Male)",
        ),
        compute_fairness(
            y_test[race_mask],
            y_test_pred_base[race_mask],
            race_test_binary,
            "race_code",
            "Race (Black vs White)",
        ),
    ]
)
display(baseline_fairness.round(4))


#plot 
plot_data = baseline_fairness.melt(
    id_vars="Attribute",
    value_vars=["SPD", "EOD", "AOD"],
    var_name="Metric",
    value_name="Value",
)

plt.figure(figsize=(10, 5))
sns.barplot(data=plot_data, x="Metric", y="Value", hue="Attribute", palette="Set2")
plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.title("Baseline Fairness Gaps (AIF360 Metrics)")
plt.ylabel("Difference (ideal = 0)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sel = baseline_fairness.melt(
    id_vars="Attribute",
    value_vars=["Selection Rate Priv", "Selection Rate Unpriv"],
    var_name="Group",
    value_name="Rate",
)
sns.barplot(data=sel, x="Attribute", y="Rate", hue="Group", palette="husl")
plt.title("Baseline Selection Rates by Group")
plt.ylabel("P(predicted >50K)")
plt.tight_layout()
plt.show()



#mitigation 
# 4.1 Reweighing
sex_train_binary = (X_train["sex"] == "Male").astype(int).to_numpy()
train_sex_ds = make_binary_dataset(y_train, sex_train_binary, "sex_code")

rw = Reweighing(
    privileged_groups=[{"sex_code": 1}],
    unprivileged_groups=[{"sex_code": 0}],
)
train_rw_ds = rw.fit_transform(train_sex_ds)
rw_weights = train_rw_ds.instance_weights

reweighed_model = make_rf_pipeline()
reweighed_model.fit(X_train, y_train, classifier__sample_weight=rw_weights)

y_val_score_rw = reweighed_model.predict_proba(X_val)[:, 1]
y_val_pred_rw = (y_val_score_rw >= 0.5).astype(int)
y_test_score_rw = reweighed_model.predict_proba(X_test)[:, 1]
y_test_pred_rw = (y_test_score_rw >= 0.5).astype(int)


#suite 
# Build BinaryLabelDataset objects for post-processing (sex-based)
sex_val_binary = (X_val["sex"] == "Male").astype(int).to_numpy()

val_true_ds = make_binary_dataset(y_val, sex_val_binary, "sex_code")
val_pred_base_ds = val_true_ds.copy(deepcopy=True)
val_pred_base_ds.labels = y_val_pred_base.reshape(-1, 1)
val_pred_base_ds.scores = y_val_score_base.reshape(-1, 1)

test_true_ds = make_binary_dataset(y_test, sex_test_binary, "sex_code")
test_pred_base_ds = test_true_ds.copy(deepcopy=True)
test_pred_base_ds.labels = y_test_pred_base.reshape(-1, 1)
test_pred_base_ds.scores = y_test_score_base.reshape(-1, 1)

# 4.2 Calibrated Equalized Odds (fnr)
ceo = CalibratedEqOddsPostprocessing(
    privileged_groups=[{"sex_code": 1}],
    unprivileged_groups=[{"sex_code": 0}],
    cost_constraint="fnr",
    seed=RANDOM_STATE,
)
ceo.fit(val_true_ds, val_pred_base_ds)
test_pred_ceo_ds = ceo.predict(test_pred_base_ds)
y_test_pred_ceo = test_pred_ceo_ds.labels.ravel().astype(int)

# 4.3 Reject Option Classification (targeting SPD)
roc = RejectOptionClassification(
    privileged_groups=[{"sex_code": 1}],
    unprivileged_groups=[{"sex_code": 0}],
    low_class_thresh=0.01,
    high_class_thresh=0.99,
    num_class_thresh=100,
    num_ROC_margin=50,
    metric_name="Statistical parity difference",
    metric_lb=-0.05,
    metric_ub=0.05,
)
roc.fit(val_true_ds, val_pred_base_ds)
test_pred_roc_ds = roc.predict(test_pred_base_ds)
y_test_pred_roc = test_pred_roc_ds.labels.ravel().astype(int)

#outputs 
model_outputs = {
    "Baseline RF": {"y_pred": y_test_pred_base, "y_score": y_test_score_base},
    "Reweighing + RF": {"y_pred": y_test_pred_rw, "y_score": y_test_score_rw},
    "Calibrated EqOdds (fnr)": {"y_pred": y_test_pred_ceo, "y_score": y_test_score_base},
    "Reject Option (SPD)": {"y_pred": y_test_pred_roc, "y_score": y_test_score_base},
}

performance_rows = []
fairness_rows = []

for model_name, out in model_outputs.items():
    performance_rows.append(perf_row(model_name, y_test, out["y_pred"], out["y_score"]))

    fairness_rows.append(
        {
            "Model": model_name,
            **compute_fairness(
                y_test,
                out["y_pred"],
                sex_test_binary,
                "sex_code",
                "Sex (Female vs Male)",
            ),
        }
    )
    fairness_rows.append(
        {
            "Model": model_name,
            **compute_fairness(
                y_test[race_mask],
                out["y_pred"][race_mask],
                race_test_binary,
                "race_code",
                "Race (Black vs White)",
            ),
        }
    )

performance_table = pd.DataFrame(performance_rows).sort_values("Accuracy", ascending=False)
fairness_table = pd.DataFrame(fairness_rows)

print("Performance on official test set")
display(performance_table.round(4))

print("Fairness metrics on official test set")
display(
    fairness_table[
        ["Model", "Attribute", "SPD", "DI", "EOD", "AOD", "Theil", "Selection Rate Priv", "Selection Rate Unpriv"]
    ].round(4)
)




# Utility-fairness tradeoff (Sex attribute as primary target)
sex_tradeoff = fairness_table[fairness_table["Attribute"] == "Sex (Female vs Male)"].merge(
    performance_table[["Model", "Accuracy", "ROC-AUC"]], on="Model", how="left"
)
sex_tradeoff["Abs EOD"] = sex_tradeoff["EOD"].abs()
sex_tradeoff["Abs SPD"] = sex_tradeoff["SPD"].abs()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.scatterplot(
    data=sex_tradeoff,
    x="Abs EOD",
    y="Accuracy",
    hue="Model",
    style="Model",
    s=220,
    ax=axes[0],
)
for _, row in sex_tradeoff.iterrows():
    axes[0].text(row["Abs EOD"] + 0.002, row["Accuracy"] + 0.001, row["Model"], fontsize=9)
axes[0].set_title("Trade-off: Accuracy vs |EOD| (Sex)")
axes[0].set_xlabel("|Equal Opportunity Difference| (lower is better)")
axes[0].set_ylabel("Accuracy")

sns.scatterplot(
    data=sex_tradeoff,
    x="DI",
    y="Accuracy",
    hue="Model",
    style="Model",
    s=220,
    ax=axes[1],
    legend=False,
)
axes[1].axvline(0.8, color="gray", linestyle="--", linewidth=1, label="80% rule threshold")
for _, row in sex_tradeoff.iterrows():
    axes[1].text(row["DI"] + 0.01, row["Accuracy"] + 0.001, row["Model"], fontsize=9)
axes[1].set_title("Trade-off: Accuracy vs DI (Sex)")
axes[1].set_xlabel("Disparate Impact (closer to 1 is better)")
axes[1].set_ylabel("Accuracy")

plt.tight_layout()
plt.show()

#focus metrics
focus_metrics = ["SPD", "EOD", "AOD"]
fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharey=True)

for ax, attr in zip(axes, ["Sex (Female vs Male)", "Race (Black vs White)"]):
    subset = fairness_table[fairness_table["Attribute"] == attr].copy()
    melted = subset.melt(
        id_vars=["Model"],
        value_vars=focus_metrics,
        var_name="Metric",
        value_name="Value",
    )
    sns.barplot(data=melted, x="Metric", y="Value", hue="Model", ax=ax, palette="tab10")
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title(attr)
    ax.set_xlabel("")
    ax.set_ylabel("Gap (ideal = 0)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(loc="lower left")

plt.suptitle("Fairness Gap Comparison Across Mitigation Strategies", y=1.02)
plt.tight_layout()
plt.show()


#suite
def spd_np(y_pred, protected_binary):
    y_pred = np.asarray(y_pred)
    protected_binary = np.asarray(protected_binary)
    return y_pred[protected_binary == 0].mean() - y_pred[protected_binary == 1].mean()


def eod_np(y_true, y_pred, protected_binary):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    protected_binary = np.asarray(protected_binary)

    priv_mask = protected_binary == 1
    unpriv_mask = protected_binary == 0

    priv_pos = y_true[priv_mask] == 1
    unpriv_pos = y_true[unpriv_mask] == 1

    tpr_priv = y_pred[priv_mask][priv_pos].mean() if priv_pos.sum() > 0 else np.nan
    tpr_unpriv = y_pred[unpriv_mask][unpriv_pos].mean() if unpriv_pos.sum() > 0 else np.nan
    return tpr_unpriv - tpr_priv


def bootstrap_ci(metric_func, y_true, y_pred, protected_binary, n_boot=500, alpha=0.05, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if metric_func is eod_np:
            val = metric_func(y_true[idx], y_pred[idx], protected_binary[idx])
        else:
            val = metric_func(y_pred[idx], protected_binary[idx])
        values.append(val)
    values = np.asarray(values)
    low = np.nanpercentile(values, 100 * (alpha / 2))
    high = np.nanpercentile(values, 100 * (1 - alpha / 2))
    return float(np.nanmean(values)), float(low), float(high)


ci_rows = []
for model_name, out in model_outputs.items():
    mean_spd, low_spd, high_spd = bootstrap_ci(
        spd_np, y_test, out["y_pred"], sex_test_binary, n_boot=400, seed=RANDOM_STATE
    )
    mean_eod, low_eod, high_eod = bootstrap_ci(
        eod_np, y_test, out["y_pred"], sex_test_binary, n_boot=400, seed=RANDOM_STATE
    )
    ci_rows.append(
        {
            "Model": model_name,
            "SPD mean": mean_spd,
            "SPD low": low_spd,
            "SPD high": high_spd,
            "EOD mean": mean_eod,
            "EOD low": low_eod,
            "EOD high": high_eod,
        }
    )

ci_table = pd.DataFrame(ci_rows)
display(ci_table.round(4))

#figure 
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax, metric in zip(axes, ["SPD", "EOD"]):
    x_pos = np.arange(len(ci_table))
    means = ci_table[f"{metric} mean"].to_numpy()
    lows = ci_table[f"{metric} low"].to_numpy()
    highs = ci_table[f"{metric} high"].to_numpy()
    err_low = means - lows
    err_high = highs - means

    ax.errorbar(
        x_pos,
        means,
        yerr=[err_low, err_high],
        fmt="o",
        capsize=6,
        linewidth=2,
        color="#1f77b4",
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ci_table["Model"], rotation=20, ha="right")
    ax.set_title(f"Bootstrap 95% CI - {metric} (Sex)")
    ax.set_ylabel("Metric value")

plt.tight_layout()
plt.show()


#pour la derniere partie on fait l'iterprepation et la recommendation 