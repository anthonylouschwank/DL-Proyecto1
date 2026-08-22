"""Script listo para el día de competencia.

Uso:
    python predict_holdout.py --input data/holdout.csv --output predictions.csv

Carga el pipeline de preprocesamiento y el modelo final ya entrenados (un
ensemble de 5 MLPs con distinta semilla, promediados — ver models/model_config.json),
genera predicciones de SalePrice sobre un CSV nuevo con el mismo formato que
train.csv, y si el CSV trae la columna SalePrice, además calcula e imprime el
RMSE. No requiere ningún paso manual adicional.
"""

import argparse
import glob
import json

import joblib
import pandas as pd
import torch

from src.evaluate import predict, predict_ensemble, rmse
from src.model import build_model

MODELS_DIR = "models"


def load_final_model():
    with open(f"{MODELS_DIR}/model_config.json") as f:
        config = json.load(f)
    preprocessor = joblib.load(f"{MODELS_DIR}/preprocessor.joblib")

    ensemble_paths = sorted(glob.glob(f"{MODELS_DIR}/ensemble_seed*.pt"))
    if ensemble_paths:
        models = []
        for path in ensemble_paths:
            model = build_model(input_dim=config["input_dim"], config=config)
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.eval()
            models.append(model)
        return models, preprocessor

    model = build_model(input_dim=config["input_dim"], config=config)
    model.load_state_dict(torch.load(f"{MODELS_DIR}/best_model.pt", map_location="cpu"))
    model.eval()
    return model, preprocessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV con el dataset held-out")
    parser.add_argument("--output", default="predictions.csv", help="CSV de salida con las predicciones")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    model_or_models, preprocessor = load_final_model()

    has_target = "SalePrice" in df.columns
    X = df.drop(columns=["SalePrice"]) if has_target else df

    if isinstance(model_or_models, list):
        y_pred = predict_ensemble(model_or_models, preprocessor, X)
    else:
        y_pred = predict(model_or_models, preprocessor, X)

    out = pd.DataFrame({"Id": df["Id"] if "Id" in df.columns else range(len(df))})
    out["Prediction"] = y_pred
    out.to_csv(args.output, index=False)
    print(f"Predicciones guardadas en {args.output} ({len(out)} filas)")

    if has_target:
        final_rmse = rmse(df["SalePrice"].values, y_pred)
        print(f"RMSE sobre {args.input}: ${final_rmse:,.2f}")


if __name__ == "__main__":
    main()
