import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

BASE = Path("12 Junin EPEN Anual 2025.csv")

df = pd.read_csv(BASE)

features_numeric = ["C208", "C318_T", "whoraT", "INGTOT"]
features_categorical = ["AREA", "C207", "C310", "C317", "C330", "C376", "C377", "OCUP300"]
features = features_numeric + features_categorical

df_model = df[df["Informal_P"].notna()].copy()
df_model = df_model[df_model["Informal_P"].isin([1, 2])].copy()
df_model["target_informal"] = (df_model["Informal_P"] == 1).astype(int)

X = df_model[features].copy()
y = df_model["target_informal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

numeric_transformer = Pipeline(
    steps=[("imputer", SimpleImputer(strategy="median"))]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, features_numeric),
        ("cat", categorical_transformer, features_categorical),
    ]
)

models = {
    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=-1,
    ),
    "Gradient Boosting Classifier": GradientBoostingClassifier(
        random_state=42,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
    ),
}

results = []
pipelines = {}
confusions = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]

    results.append(
        {
            "Modelo": name,
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "F1": round(f1_score(y_test, pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, proba), 4),
        }
    )

    pipelines[name] = pipe
    confusions[name] = confusion_matrix(y_test, pred).tolist()

metrics = pd.DataFrame(results).sort_values(["F1", "ROC_AUC"], ascending=False)
best_name = metrics.iloc[0]["Modelo"]
best_pipeline = pipelines[best_name]

def get_feature_names(preprocessor, num_features, cat_features):
    names = []
    names.extend(num_features)
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    names.extend(list(ohe.get_feature_names_out(cat_features)))
    return names

def base_name(name):
    for f in features:
        if name == f or name.startswith(f + "_"):
            return f
    return name

model = best_pipeline.named_steps["model"]
trans_feature_names = get_feature_names(
    best_pipeline.named_steps["preprocessor"],
    features_numeric,
    features_categorical,
)

importance = pd.DataFrame(
    {
        "Variable_transformada": trans_feature_names,
        "Importancia": model.feature_importances_,
    }
)
importance["Variable_base"] = importance["Variable_transformada"].map(base_name)
importance_base = (
    importance.groupby("Variable_base", as_index=False)["Importancia"]
    .sum()
    .sort_values("Importancia", ascending=False)
)
importance_base["Importancia"] = importance_base["Importancia"].round(6)

metrics.to_csv("metricas_clasificacion.csv", index=False)
importance_base.to_csv("importancia_variables_clasificacion.csv", index=False)

plt.figure(figsize=(9, 5))
top = importance_base.head(10).sort_values("Importancia")
plt.barh(top["Variable_base"], top["Importancia"])
plt.title("Importancia de variables - Clasificación EPEN Junín 2025")
plt.xlabel("Importancia")
plt.tight_layout()
plt.savefig("grafico_importancia_variables_clasificacion.png", dpi=180)
plt.close()

category_options = {}
for col in features_categorical:
    vals = sorted([v for v in X[col].dropna().unique()])
    category_options[col] = [float(v) for v in vals]

default_values = {}
for col in features_numeric:
    default_values[col] = float(np.nanmedian(X[col]))
for col in features_categorical:
    default_values[col] = float(X[col].mode(dropna=True).iloc[0])

pretty_labels = {
    "C208": "Edad",
    "C318_T": "Horas trabajadas en ocupación principal",
    "whoraT": "Total de horas trabajadas",
    "INGTOT": "Ingreso laboral mensual",
    "AREA": "Área de residencia",
    "C207": "Sexo",
    "C310": "Categoría ocupacional",
    "C317": "Variable laboral C317",
    "C330": "Deseo/disposición de trabajar más horas",
    "C376": "Nivel educativo codificado",
    "C377": "Variable educativa/laboral C377",
    "OCUP300": "Condición ocupacional",
}

bundle = {
    "model": best_pipeline,
    "best_model_name": best_name,
    "features_numeric": features_numeric,
    "features_categorical": features_categorical,
    "features": features,
    "target": "target_informal",
    "target_definition": "1 = empleo informal según Informal_P=1; 0 = empleo formal/no informal según Informal_P=2",
    "metrics": metrics.to_dict(orient="records"),
    "confusion_matrices": confusions,
    "importance": importance_base.to_dict(orient="records"),
    "category_options": category_options,
    "default_values": default_values,
    "pretty_labels": pretty_labels,
}

joblib.dump(bundle, "modelo_epen_clasificacion.joblib")

print("Modelo generado correctamente.")
print("Mejor modelo:", best_name)
print(metrics)