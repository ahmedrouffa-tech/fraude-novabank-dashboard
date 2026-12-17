"""
Feature engineering pour le TP fraude NovaBank.

Toutes les features sont construites uniquement à partir de l'information disponible
AU MOMENT de la transaction (pas de fuite depuis is_fraud ni depuis le futur).
"""

import numpy as np
import pandas as pd

# Heures classées à risque d'après l'EDA du Jour 1 (taux de fraude >> moyenne entre 0h et 5h)
NIGHT_HOURS = {0, 1, 2, 3, 4, 5}

# Catégories marchandes les plus exposées d'après l'EDA du Jour 1
HIGH_RISK_CATEGORIES = {"travel", "electronics", "online_service"}

EPS = 1e-3  # évite les divisions par zéro sur avg_amount_30d


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les features métier au dataframe. Ne modifie pas is_fraud."""
    out = df.copy()

    # 1. Écart au comportement habituel du client : une transaction n'est suspecte
    #    que si elle s'écarte de l'historique du client, pas en valeur absolue.
    out["amount_ratio_to_avg"] = out["amount"] / (out["avg_amount_30d"] + EPS)
    out["amount_deviation_abs"] = (out["amount"] - out["avg_amount_30d"]).abs()

    # 2. Risque géographique combiné : carte absente + transaction à l'étranger est un
    #    schéma classique de fraude (carte clonée utilisée à distance depuis un autre pays),
    #    plus discriminant que chaque variable seule (cf. corrélations Jour 1).
    out["card_not_present_and_foreign"] = (
        (out["card_present"] == 0) & (out["foreign_country"] == 1)
    ).astype(int)

    # 3. Score de vélocité : un fraudeur qui teste une carte volée génère souvent
    #    plusieurs tentatives rapprochées, parfois après des refus.
    out["velocity_score"] = out["txn_last_hour"] + out["num_declines_today"]

    # 4. Transaction de nuit : le taux de fraude horaire (Jour 1) est très supérieur
    #    entre 0h et 5h (jusqu'à 33% à 1h du matin vs ~0.7% en moyenne).
    out["is_night_txn"] = out["hour"].isin(NIGHT_HOURS).astype(int)

    # 5. Catégorie marchande à risque : travel / electronics / online_service
    #    concentrent le plus de fraude (Jour 1) — probablement des biens facilement
    #    revendables ou des achats non présentiels.
    out["is_high_risk_category"] = out["merchant_category"].isin(HIGH_RISK_CATEGORIES).astype(int)

    # 6. Interaction distance x étranger : une distance élevée ET une transaction à
    #    l'étranger renforcent mutuellement le signal (pas juste additif).
    out["distance_x_foreign"] = out["distance_from_home_km"] * out["foreign_country"]

    return out


ENGINEERED_FEATURE_NAMES = [
    "amount_ratio_to_avg",
    "amount_deviation_abs",
    "card_not_present_and_foreign",
    "velocity_score",
    "is_night_txn",
    "is_high_risk_category",
    "distance_x_foreign",
]
