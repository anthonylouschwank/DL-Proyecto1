"""Evaluación: predicción sobre un dataframe crudo y cálculo de RMSE."""

import numpy as np
import torch


def predict(model, preprocessor, X_raw):
    """Aplica el preprocesamiento ajustado y devuelve predicciones en dólares."""
    model.eval()
    Xt = preprocessor.transform(X_raw)
    with torch.no_grad():
        pred_log = model(torch.from_numpy(Xt)).numpy()
    return np.expm1(pred_log)


def rmse(y_true_dollars, y_pred_dollars):
    return float(np.sqrt(np.mean((np.asarray(y_true_dollars) - np.asarray(y_pred_dollars)) ** 2)))
