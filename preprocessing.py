"""
Pipeline de préprocessing réutilisable (Jour 2) — à charger tel quel au Jour 3/4/5.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "amount",
    "hour",
    "distance_from_home_km",
    "account_age_days",
    "txn_last_hour",
    "avg_amount_30d",
    "num_declines_today",
    "amount_ratio_to_avg",
    "amount_deviation_abs",
    "velocity_score",
    "distance_x_foreign",
]

BINARY_FEATURES = [
    "card_present",
    "foreign_country",
    "card_not_present_and_foreign",
    "is_night_txn",
    "is_high_risk_category",
]

CATEGORICAL_FEATURES = ["merchant_category"]

ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    - Numériques : standardisation (utile pour la régression logistique baseline ;
      neutre pour les modèles à base d'arbres).
    - Binaires : passées telles quelles (déjà 0/1).
    - Catégorielle (merchant_category) : one-hot encoding (10 modalités, peu coûteux).
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def get_output_feature_names(preprocessor: ColumnTransformer) -> list:
    """Récupère les noms de colonnes en sortie du ColumnTransformer (utile pour l'interprétabilité Jour 4)."""
    cat_names = list(
        preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
    )
    return NUMERIC_FEATURES + BINARY_FEATURES + cat_names
