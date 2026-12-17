"""
Raccourci : régénère les fichiers nécessaires au dashboard SANS passer par les notebooks.

Reproduit les étapes des notebooks 02 à 04 (mêmes paramètres, graine 42) :
  - split stratifié 70/15/15  -> data/processed/{train,val,test}.csv
  - pipeline (préprocessing + Random Forest pondéré) entraîné sur le train
  - seuil choisi sur la validation (coût : fraude ratée = montant, alerte à tort = 15 €)
  - export -> models/final_model.joblib, models/preprocessor.joblib, models/threshold.json

Usage (à la racine du projet, avec le Python des notebooks) :   python train_model.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from src.features import engineer_features  # noqa: E402
from src.preprocessing import ALL_FEATURES, build_preprocessing_pipeline  # noqa: E402

RANDOM_STATE = 42
COST_FP = 15.0

df = engineer_features(pd.read_csv(BASE / "data" / "transactions.csv"))
X, y = df[ALL_FEATURES], df["is_fraud"]
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE)

(BASE / "data" / "processed").mkdir(parents=True, exist_ok=True)
(BASE / "models").mkdir(exist_ok=True)
for nom, Xs, ys in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
    Xs.assign(is_fraud=ys).to_csv(BASE / "data" / "processed" / f"{nom}.csv", index=False)

pipe = Pipeline([
    ("prep", build_preprocessing_pipeline()),
    ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=3,
                                   n_jobs=-1, random_state=RANDOM_STATE)),
])
print("Entraînement du Random Forest (environ une minute)...")
pipe.fit(X_train, y_train)


def cout_total(y_true, proba, montants, seuil):
    pred = proba >= seuil
    cout_fn = montants[(~pred) & (y_true == 1)].sum()
    cout_fp = ((pred) & (y_true == 0)).sum() * COST_FP
    return cout_fn + cout_fp


p_val = pipe.predict_proba(X_val)[:, 1]
grille = np.linspace(0.01, 0.99, 99)
couts = [cout_total(y_val.values, p_val, X_val["amount"].values, t) for t in grille]
seuil = round(float(grille[int(np.argmin(couts))]), 2)

joblib.dump({"pipeline": pipe, "threshold": seuil, "features": ALL_FEATURES, "cost_false_positive": COST_FP,
             "model_name": "RandomForest (class_weight=balanced)", "random_state": RANDOM_STATE},
            BASE / "models" / "final_model.joblib")
joblib.dump(pipe.named_steps["prep"], BASE / "models" / "preprocessor.joblib")
(BASE / "models" / "threshold.json").write_text(
    json.dumps({"threshold": seuil, "cost_false_positive_eur": COST_FP}, indent=2), encoding="utf-8")

p_test = pipe.predict_proba(X_test)[:, 1]
tn, fp, fn, tp = confusion_matrix(y_test, (p_test >= seuil).astype(int)).ravel()
print(f"Seuil retenu (choisi sur la validation) : {seuil}")
print(f"Test : {tp} fraudes détectées sur {tp + fn}, {fp} alertes à tort, PR-AUC {average_precision_score(y_test, p_test):.2f}")
print("Fichiers écrits : models/final_model.joblib, models/preprocessor.joblib, models/threshold.json, data/processed/*.csv")
