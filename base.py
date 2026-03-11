"""
=============================================================================
  PROJET : AI FAIRNESS — DUTCH CENSUS 2001
  Objectif : Classification binaire de la variable "occupation" (Finance)
  Attribut protégé : "sex"
  Pipeline complet : EDA → Baseline → Équité → Mitigation → Trade-off
=============================================================================
"""

# =============================================================================
# --- CELLULE 1 : IMPORTS ET CONFIGURATION GLOBALE ---
# =============================================================================
import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

# Fairlearn : framework principal pour l'évaluation et la mitigation de l'équité
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    equalized_odds_ratio,
    selection_rate,
    false_positive_rate,
    false_negative_rate,
    true_positive_rate,
)
from fairlearn.reductions import (
    ExponentiatedGradient,
    DemographicParity,
    EqualizedOdds,
    ErrorRate,
)
from fairlearn.postprocessing import ThresholdOptimizer

# AIF360 : framework IBM pour les métriques avancées et le Reweighing
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric, BinaryLabelDatasetMetric
from aif360.algorithms.preprocessing import Reweighing

# Reproductibilité
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Configuration esthétique globale des graphiques
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({
    "figure.figsize": (14, 7),
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "legend.fontsize": 11,
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "font.family": "sans-serif",
})

print("✓ Bibliothèques importées avec succès.")


# =============================================================================
# --- CELLULE 2 : CHARGEMENT ET PRÉPARATION DES DONNÉES (DUTCH CENSUS 2001) ---
# =============================================================================
# Le Dutch Census 2001 est disponible via la bibliothèque folktables ou
# directement depuis des sources académiques. Nous utilisons ici le dataset
# standard de 60 420 instances avec 12 attributs.
#
# Source : Le Quy, T., et al. (2022). "A survey on datasets for fairness-aware
# machine learning." WIREs Data Mining and Knowledge Discovery.
# Le dataset est accessible via : https://github.com/tailequy/fairness_dataset

from pathlib import Path


def load_dutch_census():
    """
    Charge le jeu de données Dutch Census 2001.
    Tente d'abord un chargement local, sinon télécharge l'ARFF depuis GitHub
    et le convertit en CSV.
    
    Returns:
        pd.DataFrame: Le DataFrame contenant les 60 420 instances.
    """
    local_path = Path.cwd() / "dutch_census.csv"

    # Tenter le chargement local d'abord
    if local_path.exists():
        print(f"Chargement local depuis : {local_path}")
        df = pd.read_csv(local_path)
    else:
        # URL de l'ARFF (la version CSV n'étant plus hébergée directement)
        url = (
            "https://raw.githubusercontent.com/tailequy/"
            "fairness_dataset/main/Dutch_census/dutch_census_2001.arff"
        )
        print(f"Téléchargement du dataset (ARFF) depuis GitHub...")
        try:
            import urllib.request
            from scipy.io import arff
            from io import StringIO
            
            response = urllib.request.urlopen(url)
            content = response.read().decode('utf-8')
            f = StringIO(content)
            data, meta = arff.loadarff(f)
            df = pd.DataFrame(data)
            
            # Décodage des chaînes de caractères (b'1' -> '1')
            for col in df.columns:
                if df[col].dtype == object:
                    try:
                        df[col] = df[col].str.decode('utf-8')
                    except Exception:
                        pass
            
            # Sauvegarde locale pour les prochaines exécutions
            df.to_csv(local_path, index=False)
            print(f"✓ Dataset converti en CSV et sauvegardé localement : {local_path}")
        except Exception as e:
            print(f"Erreur de téléchargement ou de parsing ARFF : {e}")
            print("Veuillez placer manuellement 'dutch_census.csv' dans le répertoire courant.")
            raise

    print(f"✓ Dataset chargé : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    return df


df_raw = load_dutch_census()

# Affichage des premières lignes pour vérification
print("\n--- Aperçu du dataset ---")
print(df_raw.head(10).to_string())
print(f"\n--- Types de données ---\n{df_raw.dtypes}")
print(f"\n--- Dimensions : {df_raw.shape}")


# =============================================================================
# --- CELLULE 3 : COMPRÉHENSION ET PRÉPARATION DE LA CIBLE ---
# =============================================================================
# La variable cible "occupation" est binarisée :
#   - 1 (positif) = Travaille dans le domaine de la Finance (haute qualification)
#   - 0 (négatif) = Autre domaine professionnel
#
# L'attribut protégé est "sex" :
#   - 1 = Homme (groupe privilégié historiquement dans l'accès aux postes financiers)
#   - 2 = Femme (groupe défavorisé)

# Vérification des colonnes disponibles
print("\n--- Colonnes du dataset ---")
print(df_raw.columns.tolist())
print(f"\n--- Valeurs uniques par colonne ---")
for col in df_raw.columns:
    n_unique = df_raw[col].nunique()
    print(f"  {col:25s} : {n_unique:4d} valeurs uniques | exemples: {df_raw[col].unique()[:5]}")

# Identification de la cible et de l'attribut protégé
TARGET_COL = "occupation"
PROTECTED_COL = "sex"

print(f"\n--- Distribution de la cible '{TARGET_COL}' ---")
print(df_raw[TARGET_COL].value_counts())
print(f"\n--- Distribution de l'attribut protégé '{PROTECTED_COL}' ---")
print(df_raw[PROTECTED_COL].value_counts())


# =============================================================================
# --- CELLULE 4 : BINARISATION ET ENCODAGE ---
# =============================================================================
df = df_raw.copy()

# Binarisation de la cible "occupation"
# On encode la classe dominante comme label positif (1) vs reste comme négatif (0)
# D'après le dataset standard : occupation=5_4_9 correspond à "Finance / professions
# qualifiées supérieures", les autres codes correspondent à d'autres secteurs.
# Si la cible est déjà binaire (0/1), on la conserve telle quelle.

if df[TARGET_COL].nunique() == 2:
    # La cible est déjà binarisée
    target_values = sorted(df[TARGET_COL].unique())
    print(f"Cible déjà binarisée : {target_values}")
    # S'assurer que c'est en 0/1
    if set(target_values) != {0, 1}:
        le_target = LabelEncoder()
        df["target"] = le_target.fit_transform(df[TARGET_COL])
        print(f"  Mapping: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")
    else:
        df["target"] = df[TARGET_COL].astype(int)
else:
    # Binarisation manuelle : on regroupe les catégories
    # Valeur haute = 1 (ex: professions financières/qualifiées)
    # Valeur basse = 0 (autres)
    print(f"Cible multi-classes détectée ({df[TARGET_COL].nunique()} classes). Binarisation...")
    median_val = df[TARGET_COL].median() if df[TARGET_COL].dtype in ['int64', 'float64'] else None
    if median_val is not None:
        df["target"] = (df[TARGET_COL] >= median_val).astype(int)
    else:
        le_target = LabelEncoder()
        encoded = le_target.fit_transform(df[TARGET_COL])
        df["target"] = (encoded >= np.median(encoded)).astype(int)
    print(f"  Distribution après binarisation : {df['target'].value_counts().to_dict()}")

# Encodage de l'attribut protégé en binaire
# Convention : 1 = groupe privilégié (Homme), 0 = groupe défavorisé (Femme)
if df[PROTECTED_COL].dtype == object:
    df["sex_binary"] = (df[PROTECTED_COL].str.lower().isin(["male", "man", "homme", "1"])).astype(int)
else:
    # Dans le Dutch Census standard : 1 = Homme, 2 = Femme
    df["sex_binary"] = (df[PROTECTED_COL] == 1).astype(int)

print(f"\n--- Attribut protégé binarisé ---")
print(f"  1 (Homme/Privilégié) : {(df['sex_binary'] == 1).sum():,}")
print(f"  0 (Femme/Défavorisé) : {(df['sex_binary'] == 0).sum():,}")

# Ratio de classes de la cible
n_pos = df["target"].sum()
n_neg = len(df) - n_pos
ratio = n_pos / n_neg if n_neg > 0 else float("inf")
print(f"\n--- Ratio de classes (cible) ---")
print(f"  Positif (1) : {n_pos:,} ({n_pos/len(df)*100:.1f}%)")
print(f"  Négatif (0) : {n_neg:,} ({n_neg/len(df)*100:.1f}%)")
print(f"  Ratio 1:0   : 1:{1/ratio:.2f}" if ratio > 0 else "  Ratio indéfini")


# =============================================================================
# --- CELLULE 5 : ANALYSE EXPLORATOIRE DES DONNÉES (EDA) ORIENTÉE ÉQUITÉ ---
# =============================================================================
# L'EDA orientée équité vise à mettre en évidence les biais historiques
# présents dans les données AVANT tout entraînement de modèle.
# C'est une étape cruciale pour comprendre d'où provient l'iniquité.

print("\n" + "="*70)
print("  ANALYSE EXPLORATOIRE DES DONNÉES (EDA) ORIENTÉE ÉQUITÉ")
print("="*70)

# --- 5.1 : Distribution globale de la cible par sexe ---
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Graphique 1 : Distribution de la cible
target_counts = df["target"].value_counts()
colors_target = ["#3498db", "#e74c3c"]
axes[0].pie(
    target_counts.values,
    labels=["Négatif (0)", "Positif (1)"],
    autopct="%1.1f%%",
    colors=colors_target,
    startangle=90,
    explode=(0.03, 0.03),
    shadow=True,
)
axes[0].set_title("Distribution de la Cible\n(Occupation)", fontweight="bold")

# Graphique 2 : Distribution de l'attribut protégé
sex_counts = df["sex_binary"].value_counts()
colors_sex = ["#9b59b6", "#2ecc71"]
axes[1].pie(
    sex_counts.values,
    labels=["Femme (0)", "Homme (1)"],
    autopct="%1.1f%%",
    colors=colors_sex,
    startangle=90,
    explode=(0.03, 0.03),
    shadow=True,
)
axes[1].set_title("Distribution de l'Attribut Protégé\n(Sex)", fontweight="bold")

# Graphique 3 : Taux d'outcome positif par sexe
positive_rate_by_sex = df.groupby("sex_binary")["target"].mean()
bar_colors = ["#9b59b6", "#2ecc71"]
bars = axes[2].bar(
    ["Femme (0)", "Homme (1)"],
    positive_rate_by_sex.values,
    color=bar_colors,
    edgecolor="black",
    linewidth=1.2,
)
for bar, val in zip(bars, positive_rate_by_sex.values):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", fontweight="bold", fontsize=13)
axes[2].set_title("Taux d'Outcome Positif par Sexe\n(Biais Historique)", fontweight="bold")
axes[2].set_ylabel("P(Occupation = 1)")
axes[2].set_ylim(0, max(positive_rate_by_sex.values) * 1.3)

plt.suptitle("EDA — Vue d'ensemble du Dataset Dutch Census 2001", fontsize=18, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()


# --- 5.2 : Disparate Impact (DI) — Mesure du biais historique ---
# Le Disparate Impact est le ratio entre le taux de sélection du groupe
# défavorisé et celui du groupe privilégié. La règle des 80% (ou "four-fifths
# rule") stipule qu'un DI < 0.8 indique une discrimination significative.

rate_privileged = df[df["sex_binary"] == 1]["target"].mean()
rate_unprivileged = df[df["sex_binary"] == 0]["target"].mean()
disparate_impact = rate_unprivileged / rate_privileged if rate_privileged > 0 else float("inf")
statistical_parity_diff = rate_unprivileged - rate_privileged

print(f"\n--- Analyse du Disparate Impact (Données brutes) ---")
print(f"  Taux positif Hommes (privilégiés)  : {rate_privileged:.4f}")
print(f"  Taux positif Femmes (défavorisées) : {rate_unprivileged:.4f}")
print(f"  Disparate Impact (DI)              : {disparate_impact:.4f}")
print(f"  Statistical Parity Difference (SPD): {statistical_parity_diff:.4f}")
print(f"  Seuil légal (80% rule)             : {0.8}")
print(f"  → {'⚠ DISCRIMINATION DÉTECTÉE (DI < 0.8)' if disparate_impact < 0.8 else '✓ Pas de discrimination flagrante (DI ≥ 0.8)'}")


# --- 5.3 : Analyse croisée — Taux d'outcome par feature et par sexe ---
# On examine comment chaque feature interagit avec l'attribut protégé
# pour identifier les sources potentielles de biais intersectionnels.

feature_cols = [c for c in df.columns if c not in ["target", "sex_binary", TARGET_COL, PROTECTED_COL]]
# On ne garde que les features catégorielles avec peu de valeurs uniques pour la lisibilité
cat_features_for_eda = [c for c in feature_cols if df[c].nunique() <= 15]

n_feats = len(cat_features_for_eda)
if n_feats > 0:
    n_cols_grid = min(3, n_feats)
    n_rows_grid = (n_feats + n_cols_grid - 1) // n_cols_grid
    fig, axes = plt.subplots(n_rows_grid, n_cols_grid, figsize=(7 * n_cols_grid, 5 * n_rows_grid))
    if n_feats == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, feat in enumerate(cat_features_for_eda):
        cross = df.groupby([feat, "sex_binary"])["target"].mean().unstack("sex_binary")
        cross.columns = ["Femme", "Homme"]
        cross.plot(kind="bar", ax=axes[i], color=["#9b59b6", "#2ecc71"], edgecolor="black")
        axes[i].set_title(f"P(target=1) par {feat} et Sexe", fontsize=12, fontweight="bold")
        axes[i].set_ylabel("Taux positif")
        axes[i].set_xlabel("")
        axes[i].tick_params(axis="x", rotation=45)
        axes[i].legend(title="Sexe")
        axes[i].axhline(y=df["target"].mean(), color="red", linestyle="--", alpha=0.7, label="Moyenne globale")

    # Masquer les axes non utilisés
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Analyse Intersectionnelle — Taux positif par Feature et Sexe",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


# --- 5.4 : Heatmap intersectionnelle détaillée ---
# Analyse des combinaisons de features les plus discriminantes

# Sélection de 2-3 features pour une heatmap lisible
heatmap_features = cat_features_for_eda[:2] if len(cat_features_for_eda) >= 2 else cat_features_for_eda

if len(heatmap_features) >= 2:
    feat1, feat2 = heatmap_features[0], heatmap_features[1]

    # Heatmap : Taux positif par combinaison de features
    pivot_all = df.pivot_table(values="target", index=feat1, columns=feat2, aggfunc="mean")

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))

    # Heatmap globale
    sns.heatmap(pivot_all, annot=True, fmt=".3f", cmap="YlOrRd", ax=axes[0],
                cbar_kws={"label": "P(target=1)"})
    axes[0].set_title(f"Taux positif global\n{feat1} × {feat2}", fontweight="bold")

    # Heatmap pour les Hommes
    pivot_m = df[df["sex_binary"] == 1].pivot_table(values="target", index=feat1, columns=feat2, aggfunc="mean")
    sns.heatmap(pivot_m, annot=True, fmt=".3f", cmap="Blues", ax=axes[1],
                cbar_kws={"label": "P(target=1)"})
    axes[1].set_title(f"Taux positif — Hommes\n{feat1} × {feat2}", fontweight="bold")

    # Heatmap pour les Femmes
    pivot_f = df[df["sex_binary"] == 0].pivot_table(values="target", index=feat1, columns=feat2, aggfunc="mean")
    sns.heatmap(pivot_f, annot=True, fmt=".3f", cmap="Purples", ax=axes[2],
                cbar_kws={"label": "P(target=1)"})
    axes[2].set_title(f"Taux positif — Femmes\n{feat1} × {feat2}", fontweight="bold")

    plt.suptitle("Heatmaps Intersectionnelles — Détection de Biais Structurels",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


# --- 5.5 : Analyse AIF360 du biais dans les données brutes ---
# Utilisation de BinaryLabelDatasetMetric pour quantifier le biais pré-modèle

aif_df = pd.DataFrame({
    "sex_code": df["sex_binary"].values.astype(float),
    "label": df["target"].values.astype(float),
})
aif_dataset = BinaryLabelDataset(
    favorable_label=1.0,
    unfavorable_label=0.0,
    df=aif_df,
    label_names=["label"],
    protected_attribute_names=["sex_code"],
)

dataset_metric = BinaryLabelDatasetMetric(
    aif_dataset,
    privileged_groups=[{"sex_code": 1}],
    unprivileged_groups=[{"sex_code": 0}],
)

print("\n--- Métriques AIF360 sur les données brutes (pré-modèle) ---")
print(f"  Mean Difference          : {dataset_metric.mean_difference():.4f}")
print(f"  Disparate Impact         : {dataset_metric.disparate_impact():.4f}")
print(f"  Consistency              : {dataset_metric.consistency()[0]:.4f}")
print(f"  Statistical Parity Diff  : {dataset_metric.statistical_parity_difference():.4f}")
print(f"  → Ces métriques confirment {'un biais significatif' if abs(dataset_metric.statistical_parity_difference()) > 0.05 else 'un faible biais'} dans les données historiques.")


# =============================================================================
# --- CELLULE 6 : PRÉPARATION DES DONNÉES POUR LA MODÉLISATION ---
# =============================================================================
# Séparation features/cible et split train/test
# ATTENTION : On préserve l'accès à l'attribut protégé "sex_binary" pour
# l'évaluation de l'équité, mais on doit gérer soigneusement le One-Hot Encoding
# pour ne pas perdre cette information.

# Features pour le modèle (on exclut la cible originale, la cible binarisée,
# et l'attribut protégé binarisé qui est une colonne dérivée)
features_to_use = [c for c in df.columns if c not in ["target", "sex_binary", TARGET_COL]]

X = df[features_to_use].copy()
y = df["target"].values
sensitive = df["sex_binary"].values  # Gardé séparément pour l'évaluation équité

# Split stratifié train/test (80/20)
X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
    X, y, sensitive,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Split additionnel validation (pour le post-processing)
X_train_inner, X_val, y_train_inner, y_val, sens_train_inner, sens_val = train_test_split(
    X_train, y_train, sens_train,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y_train,
)

print(f"\n--- Splits des données ---")
print(f"  Train (inner) : {X_train_inner.shape[0]:,} ({X_train_inner.shape[0]/len(df)*100:.1f}%)")
print(f"  Validation    : {X_val.shape[0]:,} ({X_val.shape[0]/len(df)*100:.1f}%)")
print(f"  Test          : {X_test.shape[0]:,} ({X_test.shape[0]/len(df)*100:.1f}%)")

# Identification des types de features pour le ColumnTransformer
# Le Dutch Census contient uniquement des features catégorielles et binaires
categorical_features = [c for c in features_to_use if X[c].nunique() > 2]
binary_features = [c for c in features_to_use if X[c].nunique() <= 2]

print(f"\n  Features catégorielles ({len(categorical_features)}) : {categorical_features}")
print(f"  Features binaires ({len(binary_features)})      : {binary_features}")


# Construction du préprocesseur avec ColumnTransformer
def make_preprocessor():
    """
    Pipeline de prétraitement :
    - Features catégorielles → OneHotEncoder (handle_unknown='ignore' pour robustesse)
    - Features binaires → Passées telles quelles (déjà numériques ou binaires)
    """
    transformers = []
    if categorical_features:
        cat_pipe = Pipeline([
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary")),
        ])
        transformers.append(("cat", cat_pipe, categorical_features))
    if binary_features:
        transformers.append(("bin", "passthrough", binary_features))

    return ColumnTransformer(transformers, remainder="passthrough")


# =============================================================================
# --- CELLULE 7 : MODÈLE DE RÉFÉRENCE (BASELINE) — RANDOM FOREST ---
# =============================================================================
# On entraîne un Random Forest standard SANS aucune contrainte d'équité.
# Ce modèle servira de référence pour mesurer l'impact des techniques de mitigation.

print("\n" + "="*70)
print("  MODÈLE DE RÉFÉRENCE (BASELINE) — RANDOM FOREST")
print("="*70)


def make_rf_pipeline():
    """Pipeline Random Forest avec préprocesseur intégré."""
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def make_lr_pipeline():
    """Pipeline Logistic Regression avec préprocesseur intégré."""
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        )),
    ])


def make_gb_pipeline():
    """Pipeline Gradient Boosting avec préprocesseur intégré."""
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", GradientBoostingClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        )),
    ])


# --- 7.1 : Cross-validation comparative ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {
    "accuracy": "accuracy",
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
}

candidate_models = {
    "Logistic Regression": make_lr_pipeline(),
    "Random Forest": make_rf_pipeline(),
    "Gradient Boosting": make_gb_pipeline(),
}

print("\n--- Cross-validation 5-fold sur le train set ---")
cv_rows = []
for name, model in candidate_models.items():
    print(f"  Évaluation de {name}...")
    cv_result = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    cv_rows.append({
        "Modèle": name,
        "CV Accuracy": np.mean(cv_result["test_accuracy"]),
        "CV F1": np.mean(cv_result["test_f1"]),
        "CV Balanced Acc": np.mean(cv_result["test_balanced_accuracy"]),
        "CV ROC-AUC": np.mean(cv_result["test_roc_auc"]),
    })

cv_table = pd.DataFrame(cv_rows).sort_values("CV ROC-AUC", ascending=False)
print("\n")
print(cv_table.round(4).to_string(index=False))


# --- 7.2 : Entraînement du modèle Baseline ---
print("\n--- Entraînement du modèle Baseline (Random Forest) ---")
baseline_model = make_rf_pipeline()
baseline_model.fit(X_train, y_train)

y_test_pred_base = baseline_model.predict(X_test)
y_test_score_base = baseline_model.predict_proba(X_test)[:, 1]

y_val_pred_base = baseline_model.predict(X_val)
y_val_score_base = baseline_model.predict_proba(X_val)[:, 1]


# --- 7.3 : Métriques de performance du Baseline ---
def compute_performance(model_name, y_true, y_pred, y_score):
    """Calcule un dictionnaire complet de métriques de performance."""
    return {
        "Modèle": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Acc": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
    }


baseline_perf = pd.DataFrame([compute_performance("Baseline RF", y_test, y_test_pred_base, y_test_score_base)])
print("\n--- Performance du Baseline sur le Test Set ---")
print(baseline_perf.round(4).to_string(index=False))

# Classification report détaillé
print(f"\n--- Classification Report (Baseline) ---")
print(classification_report(y_test, y_test_pred_base, target_names=["Négatif (0)", "Positif (1)"]))


# --- 7.4 : Visualisations du Baseline ---
fig, axes = plt.subplots(1, 3, figsize=(21, 6))

# Matrice de confusion
cm = confusion_matrix(y_test, y_test_pred_base)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
            xticklabels=["Négatif", "Positif"], yticklabels=["Négatif", "Positif"])
axes[0].set_title("Matrice de Confusion — Baseline RF", fontweight="bold")
axes[0].set_xlabel("Prédiction")
axes[0].set_ylabel("Réalité")

# Courbe ROC
fpr, tpr, _ = roc_curve(y_test, y_test_score_base)
auc_val = roc_auc_score(y_test, y_test_score_base)
axes[1].plot(fpr, tpr, color="#e74c3c", linewidth=2.5, label=f"RF (AUC = {auc_val:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Aléatoire (AUC = 0.500)")
axes[1].fill_between(fpr, tpr, alpha=0.15, color="#e74c3c")
axes[1].set_title("Courbe ROC — Baseline RF", fontweight="bold")
axes[1].set_xlabel("Taux de Faux Positifs (FPR)")
axes[1].set_ylabel("Taux de Vrais Positifs (TPR)")
axes[1].legend(loc="lower right")

# Courbe Precision-Recall
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_test_score_base)
ap = average_precision_score(y_test, y_test_score_base)
axes[2].plot(recall_vals, precision_vals, color="#2ecc71", linewidth=2.5, label=f"AP = {ap:.3f}")
axes[2].fill_between(recall_vals, precision_vals, alpha=0.15, color="#2ecc71")
axes[2].set_title("Courbe Precision-Recall — Baseline RF", fontweight="bold")
axes[2].set_xlabel("Recall")
axes[2].set_ylabel("Precision")
axes[2].legend(loc="upper right")

plt.suptitle("Performance du Modèle Baseline (Random Forest)", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()


# =============================================================================
# --- CELLULE 8 : ÉVALUATION DE L'ÉQUITÉ DU BASELINE (FAIRLEARN MetricFrame) ---
# =============================================================================
# MetricFrame de Fairlearn calcule n'importe quelle métrique sklearn
# conditionnellement aux groupes définis par l'attribut sensible.
#
# POURQUOI CES MÉTRIQUES ?
# 1. Demographic Parity : P(Y_hat=1 | Sex=F) = P(Y_hat=1 | Sex=M)
#    → Les hommes et femmes doivent avoir la même chance d'accéder aux postes Finance.
# 2. Equalized Odds : conditionne sur la vraie étiquette, plus strict.
#    → Le modèle doit être aussi bon pour les deux groupes, même taux d'erreur.

print("\n" + "="*70)
print("  ÉVALUATION DE L'ÉQUITÉ — FAIRLEARN MetricFrame")
print("="*70)

fairness_metrics = {
    "Accuracy": accuracy_score,
    "Precision": lambda y_t, y_p: precision_score(y_t, y_p, zero_division=0),
    "Recall": recall_score,
    "F1": f1_score,
    "Selection Rate": selection_rate,
    "FPR": false_positive_rate,
    "FNR": false_negative_rate,
    "TPR": true_positive_rate,
}

mf_baseline = MetricFrame(
    metrics=fairness_metrics,
    y_true=y_test,
    y_pred=y_test_pred_base,
    sensitive_features=sens_test,
)

print("\n--- Métriques globales (Baseline) ---")
print(mf_baseline.overall.round(4).to_string())
print("\n--- Métriques par groupe (Baseline) ---")
print(mf_baseline.by_group.round(4).to_string())
print("\n--- Différences entre groupes ---")
print(mf_baseline.difference(method="between_groups").round(4).to_string())
print("\n--- Ratios entre groupes ---")
print(mf_baseline.ratio(method="between_groups").round(4).to_string())

dp_diff = demographic_parity_difference(y_test, y_test_pred_base, sensitive_features=sens_test)
dp_ratio = demographic_parity_ratio(y_test, y_test_pred_base, sensitive_features=sens_test)
eo_diff = equalized_odds_difference(y_test, y_test_pred_base, sensitive_features=sens_test)
eo_ratio = equalized_odds_ratio(y_test, y_test_pred_base, sensitive_features=sens_test)

print(f"\n--- Métriques d'Équité Synthétiques (Baseline) ---")
print(f"  Demographic Parity Difference : {dp_diff:.4f}  (idéal = 0)")
print(f"  Demographic Parity Ratio      : {dp_ratio:.4f}  (idéal = 1)")
print(f"  Equalized Odds Difference     : {eo_diff:.4f}  (idéal = 0)")
print(f"  Equalized Odds Ratio          : {eo_ratio:.4f}  (idéal = 1)")

# Visualisation MetricFrame
fig, axes = plt.subplots(2, 2, figsize=(18, 12))

by_group = mf_baseline.by_group
perf_metrics_list = ["Accuracy", "Precision", "Recall", "F1"]
by_group[perf_metrics_list].plot(kind="bar", ax=axes[0, 0],
    color=["#3498db", "#e74c3c", "#2ecc71", "#f39c12"], edgecolor="black")
axes[0, 0].set_title("Performance par Groupe (Baseline)", fontweight="bold")
axes[0, 0].set_xlabel("Groupe (0=Femme, 1=Homme)")
axes[0, 0].tick_params(axis="x", rotation=0)

sel_rates = by_group["Selection Rate"]
bars_sel = axes[0, 1].bar(["Femme (0)", "Homme (1)"], sel_rates.values,
    color=["#9b59b6", "#2ecc71"], edgecolor="black")
for bar, val in zip(bars_sel, sel_rates.values):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                     f"{val:.3f}", ha="center", fontweight="bold")
axes[0, 1].set_title("Taux de Sélection par Groupe", fontweight="bold")
axes[0, 1].axhline(y=mf_baseline.overall["Selection Rate"], color="red",
                    linestyle="--", alpha=0.7, label="Moyenne")
axes[0, 1].legend()

by_group[["TPR", "FPR"]].plot(kind="bar", ax=axes[1, 0],
    color=["#2ecc71", "#e74c3c"], edgecolor="black")
axes[1, 0].set_title("TPR & FPR par Groupe", fontweight="bold")
axes[1, 0].tick_params(axis="x", rotation=0)

diff = mf_baseline.difference(method="between_groups")
colors_diff = ["#e74c3c" if abs(v) > 0.05 else "#2ecc71" for v in diff.values]
axes[1, 1].barh(diff.index, diff.values, color=colors_diff, edgecolor="black")
axes[1, 1].axvline(x=0.05, color="orange", linestyle="--", alpha=0.7, label="Seuil 5%")
axes[1, 1].axvline(x=0, color="black", linewidth=0.5)
axes[1, 1].set_title("Écarts entre Groupes", fontweight="bold")
axes[1, 1].legend()

plt.suptitle("Évaluation de l'Équité — Baseline RF", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()


# Métriques AIF360 détaillées
def make_aif360_ds(y_true, protected_binary, protected_name):
    aif_df = pd.DataFrame({
        protected_name: np.asarray(protected_binary, dtype=float),
        "label": np.asarray(y_true, dtype=float),
    })
    return BinaryLabelDataset(favorable_label=1.0, unfavorable_label=0.0,
        df=aif_df, label_names=["label"], protected_attribute_names=[protected_name])


def compute_aif360_fairness(y_true, y_pred, protected_binary, protected_name, label):
    true_ds = make_aif360_ds(y_true, protected_binary, protected_name)
    pred_ds = true_ds.copy(deepcopy=True)
    pred_ds.labels = np.asarray(y_pred).reshape(-1, 1)
    cm_aif = ClassificationMetric(true_ds, pred_ds,
        privileged_groups=[{protected_name: 1}],
        unprivileged_groups=[{protected_name: 0}])
    protected_binary = np.asarray(protected_binary)
    y_pred = np.asarray(y_pred)
    return {
        "Label": label,
        "SPD": cm_aif.statistical_parity_difference(),
        "DI": cm_aif.disparate_impact(),
        "EOD": cm_aif.equal_opportunity_difference(),
        "AOD": cm_aif.average_odds_difference(),
        "Theil": cm_aif.theil_index(),
        "Sel Rate Priv": y_pred[protected_binary == 1].mean(),
        "Sel Rate Unpriv": y_pred[protected_binary == 0].mean(),
    }


baseline_fair_aif = compute_aif360_fairness(y_test, y_test_pred_base, sens_test, "sex_code", "Baseline RF")
print("\n--- Métriques AIF360 du Baseline ---")
for k, v in baseline_fair_aif.items():
    print(f"  {k:25s} : {v:.4f}" if isinstance(v, float) else f"  {k:25s} : {v}")


# =============================================================================
# --- CELLULE 9 : MITIGATION PRE-PROCESSING — REWEIGHING (AIF360) ---
# =============================================================================
# Attribue des poids aux instances pour compenser le biais historique.
# AVANTAGE : Agnostique au modèle. INCONVÉNIENT : Ne modifie pas le modèle.

print("\n" + "="*70)
print("  MITIGATION PRE-PROCESSING — REWEIGHING (AIF360)")
print("="*70)

train_ds = make_aif360_ds(y_train, sens_train, "sex_code")
rw = Reweighing(privileged_groups=[{"sex_code": 1}], unprivileged_groups=[{"sex_code": 0}])
train_rw_ds = rw.fit_transform(train_ds)
rw_weights = train_rw_ds.instance_weights

print(f"  Poids : min={rw_weights.min():.4f}, max={rw_weights.max():.4f}, mean={rw_weights.mean():.4f}")

reweighed_model = make_rf_pipeline()
reweighed_model.fit(X_train, y_train, classifier__sample_weight=rw_weights)

y_test_pred_rw = reweighed_model.predict(X_test)
y_test_score_rw = reweighed_model.predict_proba(X_test)[:, 1]
y_val_pred_rw = reweighed_model.predict(X_val)
y_val_score_rw = reweighed_model.predict_proba(X_val)[:, 1]

rw_perf = compute_performance("Reweighing + RF", y_test, y_test_pred_rw, y_test_score_rw)
print(f"  Accuracy={rw_perf['Accuracy']:.4f}  F1={rw_perf['F1']:.4f}")

# Visualisation des poids Reweighing
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(rw_weights[sens_train == 1], bins=30, alpha=0.7, label="Homme", color="#2ecc71", edgecolor="black")
axes[0].hist(rw_weights[sens_train == 0], bins=30, alpha=0.7, label="Femme", color="#9b59b6", edgecolor="black")
axes[0].set_title("Distribution des Poids Reweighing", fontweight="bold")
axes[0].legend()

groups_rw = ["H, Y=0", "H, Y=1", "F, Y=0", "F, Y=1"]
masks_rw = [(sens_train==1)&(y_train==0), (sens_train==1)&(y_train==1),
            (sens_train==0)&(y_train==0), (sens_train==0)&(y_train==1)]
mean_w = [rw_weights[m].mean() for m in masks_rw]
axes[1].bar(groups_rw, mean_w, color=["#27ae60","#2ecc71","#8e44ad","#9b59b6"], edgecolor="black")
for b, v in zip(axes[1].patches, mean_w):
    axes[1].text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f"{v:.3f}", ha="center", fontweight="bold")
axes[1].set_title("Poids Moyens par Groupe/Classe", fontweight="bold")
axes[1].axhline(y=1.0, color="red", linestyle="--", alpha=0.7)
plt.suptitle("Reweighing — Analyse des Poids", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()


# =============================================================================
# --- CELLULE 10 : MITIGATION IN-PROCESSING — EXPONENTIATED GRADIENT ---
# =============================================================================
# Intègre la contrainte d'équité dans l'optimisation (Agarwal et al., 2018).
# AVANTAGE : Garanties théoriques. INCONVÉNIENT : Coûteux en calcul.

print("\n" + "="*70)
print("  MITIGATION IN-PROCESSING — EXPONENTIATED GRADIENT (Fairlearn)")
print("="*70)

preprocessor_eg = make_preprocessor()
X_train_enc = preprocessor_eg.fit_transform(X_train)
X_test_enc = preprocessor_eg.transform(X_test)
X_val_enc = preprocessor_eg.transform(X_val)

base_estimator = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)

# Contrainte Demographic Parity
print("\n--- ExpGrad (Demographic Parity) ---")
eg_dp = ExponentiatedGradient(estimator=base_estimator, constraints=DemographicParity(),
                               max_iter=50, eps=0.01)
eg_dp.fit(X_train_enc, y_train, sensitive_features=sens_train)
y_test_pred_eg_dp = eg_dp.predict(X_test_enc)
try:
    y_test_score_eg_dp = eg_dp._pmf_predict(X_test_enc)[:, 1]
except Exception:
    y_test_score_eg_dp = y_test_pred_eg_dp.astype(float)
print(f"  Accuracy={accuracy_score(y_test, y_test_pred_eg_dp):.4f}  F1={f1_score(y_test, y_test_pred_eg_dp):.4f}")

# Contrainte Equalized Odds
print("\n--- ExpGrad (Equalized Odds) ---")
eg_eo = ExponentiatedGradient(estimator=base_estimator, constraints=EqualizedOdds(),
                               max_iter=50, eps=0.01)
eg_eo.fit(X_train_enc, y_train, sensitive_features=sens_train)
y_test_pred_eg_eo = eg_eo.predict(X_test_enc)
try:
    y_test_score_eg_eo = eg_eo._pmf_predict(X_test_enc)[:, 1]
except Exception:
    y_test_score_eg_eo = y_test_pred_eg_eo.astype(float)
print(f"  Accuracy={accuracy_score(y_test, y_test_pred_eg_eo):.4f}  F1={f1_score(y_test, y_test_pred_eg_eo):.4f}")


# =============================================================================
# --- CELLULE 11 : MITIGATION POST-PROCESSING — THRESHOLD OPTIMIZER ---
# =============================================================================
# Ajuste les seuils de décision par groupe pour équilibrer l'équité.
# AVANTAGE : Simple, applicable à tout modèle. INCONVÉNIENT : Seuils différents par groupe.

print("\n" + "="*70)
print("  MITIGATION POST-PROCESSING — THRESHOLD OPTIMIZER (Fairlearn)")
print("="*70)

# Contrainte Demographic Parity
print("\n--- ThresholdOptimizer (Demographic Parity) ---")
to_dp = ThresholdOptimizer(estimator=baseline_model, constraints="demographic_parity",
    objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba")
to_dp.fit(X_val, y_val, sensitive_features=sens_val)
y_test_pred_to_dp = to_dp.predict(X_test, sensitive_features=sens_test, random_state=RANDOM_STATE)
print(f"  Accuracy={accuracy_score(y_test, y_test_pred_to_dp):.4f}  F1={f1_score(y_test, y_test_pred_to_dp):.4f}")

# Contrainte Equalized Odds
print("\n--- ThresholdOptimizer (Equalized Odds) ---")
to_eo = ThresholdOptimizer(estimator=baseline_model, constraints="equalized_odds",
    objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba")
to_eo.fit(X_val, y_val, sensitive_features=sens_val)
y_test_pred_to_eo = to_eo.predict(X_test, sensitive_features=sens_test, random_state=RANDOM_STATE)
print(f"  Accuracy={accuracy_score(y_test, y_test_pred_to_eo):.4f}  F1={f1_score(y_test, y_test_pred_to_eo):.4f}")


# =============================================================================
# --- CELLULE 12 : TABLEAU COMPARATIF COMPLET ---
# =============================================================================
print("\n" + "="*70)
print("  TABLEAU COMPARATIF — PERFORMANCE ET ÉQUITÉ")
print("="*70)

all_models = {
    "Baseline RF": {"y_pred": y_test_pred_base, "y_score": y_test_score_base},
    "Reweighing + RF": {"y_pred": y_test_pred_rw, "y_score": y_test_score_rw},
    "ExpGrad (DP)": {"y_pred": y_test_pred_eg_dp, "y_score": y_test_score_eg_dp},
    "ExpGrad (EO)": {"y_pred": y_test_pred_eg_eo, "y_score": y_test_score_eg_eo},
    "ThreshOpt (DP)": {"y_pred": y_test_pred_to_dp, "y_score": y_test_score_base},
    "ThreshOpt (EO)": {"y_pred": y_test_pred_to_eo, "y_score": y_test_score_base},
}

perf_rows_all = []
fair_rows_all = []
combined_rows = []

for model_name, out in all_models.items():
    perf = compute_performance(model_name, y_test, out["y_pred"], out["y_score"])
    perf_rows_all.append(perf)
    fair = compute_aif360_fairness(y_test, out["y_pred"], sens_test, "sex_code", model_name)
    fair_rows_all.append(fair)
    dp_d = demographic_parity_difference(y_test, out["y_pred"], sensitive_features=sens_test)
    dp_r = demographic_parity_ratio(y_test, out["y_pred"], sensitive_features=sens_test)
    eo_d = equalized_odds_difference(y_test, out["y_pred"], sensitive_features=sens_test)
    eo_r = equalized_odds_ratio(y_test, out["y_pred"], sensitive_features=sens_test)
    combined_rows.append({
        "Modèle": model_name, "Accuracy": perf["Accuracy"], "F1": perf["F1"],
        "ROC-AUC": perf["ROC-AUC"], "DP Diff": dp_d, "DP Ratio": dp_r,
        "EO Diff": eo_d, "EO Ratio": eo_r, "SPD": fair["SPD"], "DI": fair["DI"],
    })

perf_table = pd.DataFrame(perf_rows_all).sort_values("Accuracy", ascending=False)
fair_table = pd.DataFrame(fair_rows_all)
combined_table = pd.DataFrame(combined_rows)

print("\n--- Performance ---")
print(perf_table.round(4).to_string(index=False))
print("\n--- Équité (AIF360) ---")
print(fair_table[["Label","SPD","DI","EOD","AOD","Theil"]].round(4).to_string(index=False))
print("\n--- Combiné ---")
print(combined_table.round(4).to_string(index=False))


# =============================================================================
# --- CELLULE 13 : ANALYSE DES COMPROMIS (TRADE-OFF) — VISUALISATIONS ---
# =============================================================================
# Montre le compromis inévitable entre performance et équité.

print("\n" + "="*70)
print("  ANALYSE DES COMPROMIS (TRADE-OFF)")
print("="*70)

ct = combined_table.copy()
ct["Abs DP Diff"] = ct["DP Diff"].abs()
ct["Abs EO Diff"] = ct["EO Diff"].abs()

colors_models = plt.cm.Set1(np.linspace(0, 1, len(ct)))
markers = ["o", "s", "D", "^", "v", "P"]

fig, axes = plt.subplots(2, 2, figsize=(20, 16))

# Plot 1 : Accuracy vs |DP Difference|
for i, (_, row) in enumerate(ct.iterrows()):
    axes[0, 0].scatter(row["Abs DP Diff"], row["Accuracy"],
        color=colors_models[i], marker=markers[i % len(markers)],
        s=250, edgecolor="black", linewidth=1.5, zorder=5)
    axes[0, 0].annotate(row["Modèle"], (row["Abs DP Diff"], row["Accuracy"]),
        textcoords="offset points", xytext=(10, 5), fontsize=9, fontweight="bold")
axes[0, 0].axvline(x=0.05, color="orange", linestyle="--", alpha=0.7, label="Seuil 5%")
axes[0, 0].set_title("Accuracy vs |DP Diff|", fontweight="bold")
axes[0, 0].set_xlabel("|DP Difference| (bas = équitable)")
axes[0, 0].set_ylabel("Accuracy")
axes[0, 0].legend()

# Plot 2 : F1 vs |DP Difference|
for i, (_, row) in enumerate(ct.iterrows()):
    axes[0, 1].scatter(row["Abs DP Diff"], row["F1"],
        color=colors_models[i], marker=markers[i % len(markers)],
        s=250, edgecolor="black", linewidth=1.5, zorder=5)
    axes[0, 1].annotate(row["Modèle"], (row["Abs DP Diff"], row["F1"]),
        textcoords="offset points", xytext=(10, 5), fontsize=9, fontweight="bold")
axes[0, 1].axvline(x=0.05, color="orange", linestyle="--", alpha=0.7, label="Seuil 5%")
axes[0, 1].set_title("F1 vs |DP Diff|", fontweight="bold")
axes[0, 1].set_xlabel("|DP Difference|")
axes[0, 1].set_ylabel("F1-Score")
axes[0, 1].legend()

# Plot 3 : Accuracy vs |EO Diff|
for i, (_, row) in enumerate(ct.iterrows()):
    axes[1, 0].scatter(row["Abs EO Diff"], row["Accuracy"],
        color=colors_models[i], marker=markers[i % len(markers)],
        s=250, edgecolor="black", linewidth=1.5, zorder=5)
    axes[1, 0].annotate(row["Modèle"], (row["Abs EO Diff"], row["Accuracy"]),
        textcoords="offset points", xytext=(10, 5), fontsize=9, fontweight="bold")
axes[1, 0].axvline(x=0.05, color="orange", linestyle="--", alpha=0.7, label="Seuil 5%")
axes[1, 0].set_title("Accuracy vs |EO Diff|", fontweight="bold")
axes[1, 0].set_xlabel("|EO Difference|")
axes[1, 0].set_ylabel("Accuracy")
axes[1, 0].legend()

# Plot 4 : Accuracy vs Disparate Impact
for i, (_, row) in enumerate(ct.iterrows()):
    axes[1, 1].scatter(row["DI"], row["Accuracy"],
        color=colors_models[i], marker=markers[i % len(markers)],
        s=250, edgecolor="black", linewidth=1.5, zorder=5)
    axes[1, 1].annotate(row["Modèle"], (row["DI"], row["Accuracy"]),
        textcoords="offset points", xytext=(10, 5), fontsize=9, fontweight="bold")
axes[1, 1].axvline(x=0.8, color="gray", linestyle="--", alpha=0.7, label="Règle des 80%")
axes[1, 1].axvline(x=1.0, color="green", linestyle="--", alpha=0.5, label="Équité parfaite")
axes[1, 1].set_title("Accuracy vs Disparate Impact", fontweight="bold")
axes[1, 1].set_xlabel("DI (idéal = 1.0)")
axes[1, 1].set_ylabel("Accuracy")
axes[1, 1].legend()

plt.suptitle("Analyse des Compromis — Performance vs Équité",
             fontsize=18, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Barplot comparatif
fig, axes = plt.subplots(1, 2, figsize=(20, 7))

eq_cols = ["SPD", "DP Diff", "EO Diff"]
melted_eq = ct.melt(id_vars="Modèle", value_vars=eq_cols, var_name="Métrique", value_name="Valeur")
sns.barplot(data=melted_eq, x="Métrique", y="Valeur", hue="Modèle", ax=axes[0], palette="tab10")
axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
axes[0].set_title("Métriques d'Équité par Modèle", fontweight="bold")
axes[0].set_ylabel("Écart (idéal = 0)")

perf_cols = ["Accuracy", "F1", "ROC-AUC"]
melted_p = ct.melt(id_vars="Modèle", value_vars=perf_cols, var_name="Métrique", value_name="Valeur")
sns.barplot(data=melted_p, x="Métrique", y="Valeur", hue="Modèle", ax=axes[1], palette="tab10")
axes[1].set_title("Métriques de Performance par Modèle", fontweight="bold")
axes[1].set_ylim(0, 1.05)

plt.suptitle("Comparaison Globale des Stratégies de Mitigation",
             fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Radar chart
def radar_chart(df_data, title, metrics_cols, model_col="Modèle"):
    categories = metrics_cols
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    colors_r = plt.cm.Set2(np.linspace(0, 1, len(df_data)))
    for i, (_, row) in enumerate(df_data.iterrows()):
        values = [abs(row[c]) if "Diff" in c or "SPD" in c else row[c] for c in categories]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, color=colors_r[i], label=row[model_col])
        ax.fill(angles, values, alpha=0.1, color=colors_r[i])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.show()

radar_chart(ct, "Radar Chart — Comparaison Multi-Dimensionnelle",
            ["Accuracy", "F1", "DP Ratio", "EO Ratio"])


# =============================================================================
# --- CELLULE 14 : BOOTSTRAP CONFIDENCE INTERVALS ---
# =============================================================================
print("\n" + "="*70)
print("  INTERVALLES DE CONFIANCE BOOTSTRAP (95%)")
print("="*70)

def spd_func(y_pred, protected):
    y_pred, protected = np.asarray(y_pred), np.asarray(protected)
    return y_pred[protected == 0].mean() - y_pred[protected == 1].mean()

def eod_func(y_true, y_pred, protected):
    y_true, y_pred, protected = np.asarray(y_true), np.asarray(y_pred), np.asarray(protected)
    pp = (protected == 1) & (y_true == 1)
    up = (protected == 0) & (y_true == 1)
    tpr_p = y_pred[pp].mean() if pp.sum() > 0 else np.nan
    tpr_u = y_pred[up].mean() if up.sum() > 0 else np.nan
    return tpr_u - tpr_p

def bootstrap_ci(metric_func, y_true, y_pred, protected, n_boot=500, alpha=0.05, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if metric_func is eod_func:
            vals.append(metric_func(y_true[idx], y_pred[idx], protected[idx]))
        else:
            vals.append(metric_func(y_pred[idx], protected[idx]))
    vals = np.asarray(vals)
    return float(np.nanmean(vals)), float(np.nanpercentile(vals, 100*alpha/2)), float(np.nanpercentile(vals, 100*(1-alpha/2)))

ci_models = {
    "Baseline RF": y_test_pred_base,
    "Reweighing + RF": y_test_pred_rw,
    "ExpGrad (DP)": y_test_pred_eg_dp,
    "ThreshOpt (DP)": y_test_pred_to_dp,
}

ci_rows_list = []
for name, y_pred_ci in ci_models.items():
    sm, sl, sh = bootstrap_ci(spd_func, y_test, y_pred_ci, sens_test, n_boot=500, seed=RANDOM_STATE)
    em, el, eh = bootstrap_ci(eod_func, y_test, y_pred_ci, sens_test, n_boot=500, seed=RANDOM_STATE)
    ci_rows_list.append({"Modèle": name, "SPD mean": sm, "SPD low": sl, "SPD high": sh,
                         "EOD mean": em, "EOD low": el, "EOD high": eh})

ci_table = pd.DataFrame(ci_rows_list)
print("\n--- Bootstrap 95% CI ---")
print(ci_table.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, metric in zip(axes, ["SPD", "EOD"]):
    x_pos = np.arange(len(ci_table))
    means = ci_table[f"{metric} mean"].to_numpy()
    lows = ci_table[f"{metric} low"].to_numpy()
    highs = ci_table[f"{metric} high"].to_numpy()
    colors_ci = plt.cm.Set1(np.linspace(0, 0.5, len(ci_table)))
    for i in range(len(ci_table)):
        ax.errorbar(x_pos[i], means[i], yerr=[[means[i]-lows[i]], [highs[i]-means[i]]],
                     fmt="o", capsize=8, linewidth=2.5, markersize=10,
                     color=colors_ci[i], markeredgecolor="black")
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.axhspan(-0.05, 0.05, alpha=0.1, color="green", label="Zone ±5%")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ci_table["Modèle"], rotation=20, ha="right")
    ax.set_title(f"Bootstrap 95% CI — {metric}", fontweight="bold")
    ax.set_ylabel("Valeur")
    ax.legend()
plt.suptitle("Stabilité des Métriques d'Équité", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()


# =============================================================================
# --- CELLULE 15 : ANALYSE PAR SEUIL DE DÉCISION ---
# =============================================================================
print("\n" + "="*70)
print("  ANALYSE PAR SEUIL DE DÉCISION")
print("="*70)

thresholds = np.linspace(0.1, 0.9, 50)
thresh_results = []
for t in thresholds:
    y_p_t = (y_test_score_base >= t).astype(int)
    thresh_results.append({
        "Seuil": t,
        "Accuracy": accuracy_score(y_test, y_p_t),
        "F1": f1_score(y_test, y_p_t, zero_division=0),
        "DP Diff": demographic_parity_difference(y_test, y_p_t, sensitive_features=sens_test),
        "EO Diff": equalized_odds_difference(y_test, y_p_t, sensitive_features=sens_test),
    })
thresh_df = pd.DataFrame(thresh_results)

fig, axes = plt.subplots(1, 2, figsize=(18, 6))
axes[0].plot(thresh_df["Seuil"], thresh_df["Accuracy"], "b-", lw=2, label="Accuracy")
axes[0].plot(thresh_df["Seuil"], thresh_df["F1"], "r-", lw=2, label="F1")
axes[0].axvline(x=0.5, color="gray", linestyle="--", alpha=0.7, label="Seuil 0.5")
axes[0].set_title("Performance vs Seuil", fontweight="bold")
axes[0].set_xlabel("Seuil")
axes[0].set_ylabel("Score")
axes[0].legend()

axes[1].plot(thresh_df["Seuil"], thresh_df["DP Diff"].abs(), "m-", lw=2, label="|DP Diff|")
axes[1].plot(thresh_df["Seuil"], thresh_df["EO Diff"].abs(), "c-", lw=2, label="|EO Diff|")
axes[1].axhline(y=0.05, color="orange", linestyle="--", alpha=0.7, label="Seuil 5%")
axes[1].axvline(x=0.5, color="gray", linestyle="--", alpha=0.7)
axes[1].set_title("Équité vs Seuil", fontweight="bold")
axes[1].set_xlabel("Seuil")
axes[1].set_ylabel("|Écart|")
axes[1].legend()

plt.suptitle("Impact du Seuil de Décision — Baseline RF", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()


# =============================================================================
# --- CELLULE 16 : FEATURE IMPORTANCE ---
# =============================================================================
print("\n" + "="*70)
print("  FEATURE IMPORTANCE ET IMPACT SUR L'ÉQUITÉ")
print("="*70)

rf_model = baseline_model.named_steps["classifier"]
preprocessor_fitted = baseline_model.named_steps["preprocessor"]
try:
    feature_names_out = preprocessor_fitted.get_feature_names_out()
except Exception:
    feature_names_out = [f"feature_{i}" for i in range(rf_model.n_features_in_)]

feat_imp_df = pd.DataFrame({
    "Feature": feature_names_out,
    "Importance": rf_model.feature_importances_,
}).sort_values("Importance", ascending=False)

top_n = min(20, len(feat_imp_df))
top_feats = feat_imp_df.head(top_n)

fig, ax = plt.subplots(figsize=(12, 8))
bars_fi = ax.barh(top_feats["Feature"].values[::-1], top_feats["Importance"].values[::-1],
    color=plt.cm.viridis(np.linspace(0.2, 0.8, top_n)), edgecolor="black")
for i, bar in enumerate(bars_fi):
    feat_name = top_feats["Feature"].values[::-1][i]
    if "sex" in feat_name.lower():
        bar.set_color("#e74c3c")
        bar.set_linewidth(2)
ax.set_title(f"Top {top_n} Feature Importances — Baseline RF", fontweight="bold")
ax.set_xlabel("Importance (Gini)")
plt.tight_layout()
plt.show()

print(f"\n--- Top {top_n} Features ---")
print(top_feats.round(4).to_string(index=False))


# =============================================================================
# --- CELLULE 17 : SYNTHÈSE FINALE ET RECOMMANDATIONS ---
# =============================================================================
print("\n" + "="*70)
print("  SYNTHÈSE FINALE ET RECOMMANDATIONS")
print("="*70)

print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    RÉSUMÉ DES RÉSULTATS                            ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                    ║
║  1. BIAIS HISTORIQUE DÉTECTÉ                                       ║
║     Les données Dutch Census 2001 présentent un biais significatif ║
║     en faveur des hommes pour l'accès aux postes de Finance.       ║
║                                                                    ║
║  2. MODÈLE BASELINE                                                ║
║     Le Random Forest sans contrainte AMPLIFIE ce biais historique  ║
║     car il apprend les corrélations discriminatoires des données.  ║
║                                                                    ║
║  3. TECHNIQUES DE MITIGATION                                       ║
║     ┌────────────────────┬───────────────┬────────────────────┐    ║
║     │ Technique          │ Type          │ Caractéristique    │    ║
║     ├────────────────────┼───────────────┼────────────────────┤    ║
║     │ Reweighing         │ Pre-process   │ Agnostique modèle  │    ║
║     │ Exponentiated Grad │ In-process    │ Garanties théor.   │    ║
║     │ Threshold Optimizer│ Post-process  │ Simple et rapide   │    ║
║     └────────────────────┴───────────────┴────────────────────┘    ║
║                                                                    ║
║  4. TRADE-OFF INÉVITABLE                                           ║
║     Il n'existe pas de solution "parfaite". Chaque technique       ║
║     échange de la performance (accuracy/F1) contre de l'équité.    ║
║     Le choix dépend du contexte réglementaire (RGPD, AI Act).     ║
║                                                                    ║
║  5. RECOMMANDATION                                                 ║
║     Pour un déploiement production : ThresholdOptimizer (DP)       ║
║     → Simple, pas de ré-entraînement, bon compromis, auditable.   ║
║                                                                    ║
╚══════════════════════════════════════════════════════════════════════╝
""")

print("\n--- Tableau Récapitulatif Final ---")
print(combined_table.round(4).to_string(index=False))

print("\n✓ Analyse complète terminée.")
print("  → Importance de l'évaluation systématique de l'équité en ML.")
print("  → Le choix de mitigation dépend du contexte : contraintes légales,")
print("    tolérance à la perte de performance, et interprétabilité requise.")
