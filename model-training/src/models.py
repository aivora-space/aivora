import random

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier


MODEL_REGISTRY = {
    "E01": ("lr", 11),
    "E02": ("gb", 11),
    "E03": ("mlp", 11),
    "E04": ("lr", 11),
    "E05": ("gb", 11),
    "E06": ("mlp", 11),
    "E07": ("lr", 22),
    "E08": ("gb", 22),
    "E09": ("mlp", 22),
    "E10": ("cnn", 1024),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


class MLP(nn.Module):
    def __init__(self, inputs):
        super().__init__()

        if inputs not in (11, 22):
            raise ValueError("Invalid input dimension")

        self.network = nn.Sequential(
            nn.Linear(inputs, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


class SiameseCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=128,
            embedding_dim=16,
            padding_idx=0,
        )

        self.conv = nn.Conv1d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
        )

        self.output = nn.Linear(32, 1)

    def encode(self, ids, mask):
        x = self.embedding(ids.long())
        x = x.transpose(1, 2)
        x = self.conv(x).relu()

        valid = mask.bool().unsqueeze(1)

        x = x.masked_fill(~valid, float("-inf"))

        pooled = x.amax(dim=2)

        return torch.where(
            valid.any(dim=2),
            pooled,
            torch.zeros_like(pooled),
        )

    def forward(self, a, b, mask_a, mask_b):
        ha = self.encode(a, mask_a)
        hb = self.encode(b, mask_b)

        difference = torch.abs(ha - hb)

        return self.output(difference).squeeze(-1)


def create_model(model_id, config=None, seed=42):
    config = dict(config or {})

    set_seed(seed)

    family, dimension = MODEL_REGISTRY[model_id]

    if family == "lr":
        return LogisticRegression(
            C=config.get("C", 1.0),
            solver="lbfgs",
            fit_intercept=True,
            max_iter=2000,
            tol=1e-8,
            random_state=seed,
        )

    if family == "gb":
        return GradientBoostingClassifier(
            n_estimators=config.get("n_estimators", 64),
            max_depth=config.get("max_depth", 3),
            learning_rate=config.get("learning_rate", 0.1),
            min_samples_leaf=config.get("min_samples_leaf", 20),
            subsample=1.0,
            loss="log_loss",
            random_state=seed,
        )

    if family == "mlp":
        return MLP(dimension)

    if family == "cnn":
        return SiameseCNN()

    raise ValueError("Unknown model family")


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for model_id, (family, dimension) in MODEL_REGISTRY.items():
        model = create_model(model_id)

        if family in ("mlp", "cnn"):
            print(model_id, family, parameter_count(model))
        else:
            print(model_id, family, dimension)

    assert parameter_count(create_model("E03")) == 337
    assert parameter_count(create_model("E06")) == 337
    assert parameter_count(create_model("E09")) == 513
    assert parameter_count(create_model("E10")) == 3649

    print("G4_MODEL_ARCHITECTURES=PASS")
