"""Evaluación: predicción sobre un dataframe crudo y cálculo de RMSE."""

import numpy as np
import torch

# Cota de seguridad sobre la predicción en escala log, con margen generoso
# alrededor del rango real de SalePrice en train ($34,900 - $745,000). Sin esto,
# un error de pocos puntos en escala log (p.ej. por una inicialización de pesos
# desafortunada) se amplifica al revertir con expm1 y puede producir predicciones
# de millones de dólares que dominan por completo el RMSE (ver notebook, sección
# 2.4 — análisis de errores).
PRED_LOG_MIN = np.log1p(20000)
PRED_LOG_MAX = np.log1p(1_200_000)


def predict(model, preprocessor, X_raw):
    """Aplica el preprocesamiento ajustado y devuelve predicciones en dólares."""
    model.eval()
    Xt = preprocessor.transform(X_raw)
    with torch.no_grad():
        pred_log = model(torch.from_numpy(Xt)).numpy()
    pred_log = np.clip(pred_log, PRED_LOG_MIN, PRED_LOG_MAX)
    return np.expm1(pred_log)


def predict_ensemble(models, preprocessor, X_raw):
    """Promedia en escala log las predicciones de varios modelos (mismo preprocessor).

    Promediar diluye los casos en los que un modelo individual "alucina" un valor
    absurdo por una inicialización desafortunada (ver notebook, sección 2.4) —
    es poco probable que varios modelos fallen de la misma forma en el mismo caso.
    """
    Xt = preprocessor.transform(X_raw)
    Xt_t = torch.from_numpy(Xt)
    preds_log = []
    with torch.no_grad():
        for model in models:
            model.eval()
            preds_log.append(model(Xt_t).numpy())
    avg_log = np.mean(preds_log, axis=0)
    avg_log = np.clip(avg_log, PRED_LOG_MIN, PRED_LOG_MAX)
    return np.expm1(avg_log)


def rmse(y_true_dollars, y_pred_dollars):
    return float(np.sqrt(np.mean((np.asarray(y_true_dollars) - np.asarray(y_pred_dollars)) ** 2)))
