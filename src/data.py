"""Pipeline de preprocesamiento del dataset de viviendas (Proyecto 1, CC3092).

Decisiones documentadas y justificadas en notebooks/01_eda.ipynb (sección 2.1).
El objeto `HousingPreprocessor` es el ÚNICO punto de transformación: se ajusta
una vez sobre train y el mismo objeto serializado (joblib) se reutiliza tal
cual sobre el dataset held-out del día de competencia, para garantizar que
ambos pasan por exactamente el mismo pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "SalePrice"

DROP_COLS = ["Id", "Utilities", "PoolQC", "MiscFeature"]

# NA significa "la vivienda no tiene esta característica" (ver EDA sección 3)
NONE_MEANS_ABSENT_CAT = [
    "Alley", "MasVnrType", "BsmtQual", "BsmtCond", "BsmtExposure",
    "BsmtFinType1", "BsmtFinType2", "FireplaceQu", "GarageType",
    "GarageFinish", "GarageQual", "GarageCond", "Fence",
]
NONE_MEANS_ABSENT_NUM = ["GarageYrBlt", "MasVnrArea"]

QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
QUALITY_SCALE_COLS = [
    "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
    "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond",
]
ORDINAL_MAPS = {col: QUALITY_MAP for col in QUALITY_SCALE_COLS}
ORDINAL_MAPS.update({
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Fence": {"None": 0, "MnWw": 1, "GdWo": 2, "MnPrv": 3, "GdPrv": 4},
    "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
})
ORDINAL_COLS = list(ORDINAL_MAPS.keys())

# outliers documentados en el EDA: GrLivArea > 4000 con precio anómalamente bajo
OUTLIER_QUERY = "GrLivArea > 4000 and SalePrice < 300000"


def remove_known_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina los outliers documentados en el EDA. Solo debe usarse sobre train."""
    mask = df.eval(OUTLIER_QUERY)
    return df.loc[~mask].reset_index(drop=True)


class HousingPreprocessor(BaseEstimator, TransformerMixin):
    """Limpieza + codificación + escalado, como un único transformer sklearn.

    fit(): aprende medianas de LotFrontage por Neighborhood, moda de Electrical,
    y ajusta el ColumnTransformer interno (imputación + escalado numérico,
    imputación + one-hot nominal) — todo únicamente sobre los datos de entrada
    a fit (nunca sobre val/test/held-out).
    """

    SKEW_THRESHOLD = 0.75

    def __init__(self):
        self.nominal_cols_ = None
        self.numeric_like_cols_ = None
        self.skewed_cols_ = []

    def _clean(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=[c for c in DROP_COLS if c in X.columns], errors="ignore").copy()

        for col in NONE_MEANS_ABSENT_CAT:
            X[col] = X[col].fillna("None")
        for col in NONE_MEANS_ABSENT_NUM:
            X[col] = X[col].fillna(0)

        # LotFrontage: mediana por barrio (aprendida en fit), con fallback a mediana global
        X["LotFrontage"] = X["LotFrontage"].fillna(X["Neighborhood"].map(self.lotfrontage_by_neighborhood_))
        X["LotFrontage"] = X["LotFrontage"].fillna(self.lotfrontage_global_median_)

        X["Electrical"] = X["Electrical"].fillna(self.electrical_mode_)

        for col, mapping in ORDINAL_MAPS.items():
            X[col] = X[col].map(mapping)

        # features derivadas (conocidas por aportar señal fuerte en este dataset)
        X["TotalSF"] = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
        X["HouseAge"] = X["YrSold"] - X["YearBuilt"]
        X["RemodAge"] = X["YrSold"] - X["YearRemodAdd"]
        X["TotalBath"] = X["FullBath"] + 0.5 * X["HalfBath"] + X["BsmtFullBath"] + 0.5 * X["BsmtHalfBath"]
        X["TotalPorchSF"] = (
            X["OpenPorchSF"] + X["EnclosedPorch"] + X["3SsnPorch"] + X["ScreenPorch"] + X["WoodDeckSF"]
        )
        X["QualityArea"] = X["OverallQual"] * X["GrLivArea"]

        # log1p en columnas numéricas con sesgo fuerte (mismo criterio que se usó
        # para SalePrice en el EDA) — aprendido en fit sobre los nombres de columna,
        # no sobre estadísticos de esta llamada, así que es seguro aplicarlo también
        # en transform() sobre datos nuevos.
        if self.skewed_cols_:
            X[self.skewed_cols_] = np.log1p(X[self.skewed_cols_].clip(lower=0))

        return X

    def fit(self, X: pd.DataFrame, y=None):
        X = X.drop(columns=[c for c in DROP_COLS if c in X.columns], errors="ignore").copy()
        for col in NONE_MEANS_ABSENT_CAT:
            X[col] = X[col].fillna("None")

        self.lotfrontage_by_neighborhood_ = X.groupby("Neighborhood")["LotFrontage"].median()
        self.lotfrontage_global_median_ = X["LotFrontage"].median()
        self.electrical_mode_ = X["Electrical"].mode(dropna=True).iloc[0]

        self.skewed_cols_ = []  # aún no decidido: _clean() no debe log-transformar todavía
        X_clean = self._clean(X)

        self.nominal_cols_ = [
            c for c in X_clean.select_dtypes(include="object").columns
        ]
        self.numeric_like_cols_ = [c for c in X_clean.columns if c not in self.nominal_cols_]

        skews = X_clean[self.numeric_like_cols_].skew()
        self.skewed_cols_ = skews[skews.abs() > self.SKEW_THRESHOLD].index.tolist()
        X_clean[self.skewed_cols_] = np.log1p(X_clean[self.skewed_cols_].clip(lower=0))

        self.column_transformer_ = ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), self.numeric_like_cols_),
            ("nominal", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), self.nominal_cols_),
        ])
        self.column_transformer_.fit(X_clean)
        self.n_features_out_ = self.column_transformer_.transform(X_clean.iloc[:1]).shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_clean = self._clean(X)
        return self.column_transformer_.transform(X_clean).astype(np.float32)


def load_raw(path: str = "data/train.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def load_and_split(
    path: str = "data/train.csv",
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
):
    """Devuelve (X_train, X_val, X_test, y_train, y_val, y_test) sin transformar.

    - Los outliers documentados se eliminan antes de cualquier split.
    - y_* está en escala log1p(SalePrice) (ver justificación en el EDA).
    - test_size se reserva y NO se toca hasta la Fase 3 (simula el held-out real).
    """
    df = load_raw(path)
    df = remove_known_outliers(df)

    X = df.drop(columns=[TARGET])
    y = np.log1p(df[TARGET].values.astype(np.float32))

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=val_size + test_size, random_state=random_state
    )
    relative_test_size = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_size, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
