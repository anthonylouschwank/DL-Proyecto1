"""Loop de entrenamiento del MLP: early stopping + curvas de RMSE por época."""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.model import build_model


def _to_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def rmse_dollars(y_true_log, y_pred_log):
    """RMSE en escala de dólares (revierte el log1p usado para entrenar)."""
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def train_model(X_train, y_train, X_val, y_val, config: dict, verbose: bool = False):
    """Entrena un MLP con early stopping sobre val_loss (MSE en escala log).

    config admite: hidden_layers, activation, dropout, batchnorm, lr,
    weight_decay, batch_size, max_epochs, patience.
    Devuelve (model, history) donde history tiene curvas por época y el
    mejor RMSE (log y dólares) alcanzado en validación.
    """
    torch.manual_seed(config.get("seed", 42))

    model = build_model(input_dim=X_train.shape[1], config=config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.get("lr", 1e-3),
        weight_decay=config.get("weight_decay", 0.0),
    )
    # loss_fn: la que se usa para el backward (puede ser mas robusta a outliers,
    # ej. Huber). mse_fn: siempre MSE, se usa para reportar RMSE y decidir el
    # early stopping, para que las curvas sean comparables entre configs aunque
    # cambie la loss de entrenamiento.
    loss_fn = torch.nn.HuberLoss(delta=1.0) if config.get("loss_type") == "huber" else torch.nn.MSELoss()
    mse_fn = torch.nn.MSELoss()

    train_loader = _to_loader(X_train, y_train, config.get("batch_size", 32), shuffle=True)
    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    max_epochs = config.get("max_epochs", 200)
    patience = config.get("patience", 20)

    history = {"train_rmse_log": [], "val_rmse_log": [], "val_rmse_dollars": []}
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    best_epoch = 0

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_pred_epoch = model(X_train_t)
            train_rmse = float(np.sqrt(mse_fn(train_pred_epoch, y_train_t).item()))

            val_pred = model(X_val_t)
            val_loss = mse_fn(val_pred, y_val_t).item()
            val_rmse = float(np.sqrt(val_loss))
            val_rmse_dollars = rmse_dollars(y_val, val_pred.numpy())

        history["train_rmse_log"].append(train_rmse)
        history["val_rmse_log"].append(val_rmse)
        history["val_rmse_dollars"].append(val_rmse_dollars)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            best_epoch = epoch
        else:
            epochs_without_improvement += 1

        if verbose and epoch % 10 == 0:
            print(f"epoch {epoch:3d}  train_rmse(log)={train_rmse:.4f}  "
                  f"val_rmse(log)={val_rmse:.4f}  val_rmse($)={val_rmse_dollars:,.0f}")

        if epochs_without_improvement >= patience:
            if verbose:
                print(f"Early stopping en epoch {epoch} (mejor epoch: {best_epoch})")
            break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_rmse_log"] = history["val_rmse_log"][best_epoch]
    history["best_val_rmse_dollars"] = history["val_rmse_dollars"][best_epoch]

    with torch.no_grad():
        model.eval()
        train_pred = model(torch.from_numpy(X_train))
        history["best_train_rmse_dollars"] = rmse_dollars(y_train, train_pred.numpy())

    return model, history
