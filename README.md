# Proyecto 1 — Competencia de Modelación (MLP)

CC3092 Deep Learning y Sistemas Inteligentes. Predicción de `SalePrice` con un
Multi-Layer Perceptron en PyTorch.

## Estructura

```
data/train.csv                 dataset de entrenamiento entregado en el curso
src/data.py                    pipeline de preprocesamiento (HousingPreprocessor)
src/model.py                   arquitectura del MLP (configurable)
src/train.py                   loop de entrenamiento con early stopping
src/evaluate.py                predicción + cálculo de RMSE
notebooks/01_eda.ipynb         sección 2.1 — análisis exploratorio de datos
notebooks/02_proyecto.ipynb    secciones 2.2–2.6 — metodología, iteraciones,
                                discusión, conclusiones, link al repo
experiments/iteraciones.csv    tabla con las 10 iteraciones corridas
experiments/plots/             curvas de entrenamiento por iteración
experiments/history/           historial completo (loss/RMSE por época) en JSON
models/preprocessor.joblib     pipeline de preprocesamiento ajustado (fit sobre train+val)
models/best_model.pt           pesos del modelo final (arquitectura de iter09)
models/model_config.json       hiperparámetros necesarios para reconstruir el modelo
models/final_metrics.json      métricas del modelo final
predict_holdout.py             script listo para el día de competencia
```

## Reproducir el entorno

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install -r requirements.txt
```

## Reproducir el entrenamiento

1. `notebooks/01_eda.ipynb` — análisis exploratorio y justificación de las
   decisiones de preprocesamiento.
2. Las decisiones del EDA están implementadas en `src/data.py`
   (`HousingPreprocessor`, `load_and_split`).
3. `src/model.py` + `src/train.py` — arquitectura y loop de entrenamiento,
   usados para correr las 10 iteraciones documentadas en
   `experiments/iteraciones.csv` (ver `notebooks/02_proyecto.ipynb` sección 2.3
   para el detalle de cada una).
4. El modelo final (config de `iter09`) se entrena sobre train+val combinados
   (85% del dataset), se evalúa una única vez sobre el 15% de test reservado, y
   se guarda en `models/`.

## Generar predicciones el día de la competencia

```bash
python predict_holdout.py --input ruta/al/dataset_holdout.csv --output predictions.csv
```

- Aplica **el mismo** pipeline de preprocesamiento serializado en
  `models/preprocessor.joblib` (mismos parámetros de imputación/escalado que en
  entrenamiento, sin reajustar nada).
- Genera `predictions.csv` con columnas `Id, SalePrice_pred`.
- Si el CSV de entrada incluye la columna `SalePrice`, además imprime el RMSE
  en consola — sin ningún paso manual adicional.

### Resultado del modelo final

RMSE sobre el test reservado (15% del dataset, nunca usado en entrenamiento ni
en la búsqueda de hiperparámetros): **$57,868** (ver `models/final_metrics.json`
y sección 2.5 de `notebooks/02_proyecto.ipynb`).
