"""Arquitectura de MLP configurable (PyTorch) para regresión de SalePrice."""

import torch.nn as nn

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh,
}


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_layers=(128, 64),
        activation: str = "relu",
        dropout: float = 0.0,
        batchnorm: bool = False,
    ):
        super().__init__()
        act_cls = ACTIVATIONS[activation]

        layers = []
        prev_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev_dim, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(act_cls())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_model(input_dim: int, config: dict) -> MLP:
    return MLP(
        input_dim=input_dim,
        hidden_layers=config.get("hidden_layers", (128, 64)),
        activation=config.get("activation", "relu"),
        dropout=config.get("dropout", 0.0),
        batchnorm=config.get("batchnorm", False),
    )
