import numpy as np
import pytest
import torch

from models import (
    MODEL_REGISTRY,
    create_model,
    parameter_count,
)


def test_registry():
    assert sorted(MODEL_REGISTRY) == [
        f"E{i:02d}" for i in range(1, 11)
    ]


@pytest.mark.parametrize(
    "model_id, expected",
    [("E03", 337), ("E06", 337), ("E09", 513), ("E10", 3649)],
)
def test_parameter_count(model_id, expected):
    assert parameter_count(create_model(model_id)) == expected


@pytest.mark.parametrize("model_id", ["E03", "E06", "E09"])
def test_mlp_forward(model_id):
    model = create_model(model_id)
    dimension = MODEL_REGISTRY[model_id][1]

    result = model(torch.zeros(16, dimension))

    assert result.shape == (16,)
    assert torch.isfinite(result).all()


@pytest.mark.parametrize(
    "model_id",
    ["E01", "E02", "E04", "E05", "E07", "E08"],
)
def test_classical_fit(model_id):
    model = create_model(model_id)
    dimension = MODEL_REGISTRY[model_id][1]

    rng = np.random.default_rng(42)
    x = rng.random((100, dimension))
    y = (x[:, 0] > 0.5).astype(np.uint8)

    model.fit(x, y)

    scores = model.predict_proba(x)

    assert scores.shape == (100, 2)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


def test_cnn_symmetry():
    model = create_model("E10").eval()

    a = torch.randint(2, 83, (4, 1024))
    b = torch.randint(2, 83, (4, 1024))

    mask = torch.ones(4, 1022, dtype=torch.bool)

    with torch.no_grad():
        ab = model(a, b, mask, mask)
        ba = model(b, a, mask, mask)

    assert torch.equal(ab, ba)


def test_cnn_invalid_windows():
    model = create_model("E10").eval()

    a = torch.zeros(2, 1024, dtype=torch.long)
    b = torch.randint(2, 83, (2, 1024))
    mask = torch.zeros(2, 1022, dtype=torch.bool)

    with torch.no_grad():
        ha = model.encode(a, mask)
        hb = model.encode(b, mask)

    assert torch.equal(ha, torch.zeros_like(ha))
    assert torch.equal(hb, torch.zeros_like(hb))


def test_cnn_mask_isolation():
    model = create_model("E10").eval()

    a = torch.randint(2, 83, (2, 1024))
    b = a.clone()

    b[:, 3:] = torch.randint(2, 83, (2, 1021))

    mask = torch.zeros(2, 1022, dtype=torch.bool)
    mask[:, 0] = True

    with torch.no_grad():
        ha = model.encode(a, mask)
        hb = model.encode(b, mask)

    assert torch.equal(ha, hb)


def test_cnn_backpropagation():
    model = create_model("E10")

    a = torch.randint(2, 83, (4, 1024))
    b = torch.randint(2, 83, (4, 1024))

    mask = torch.ones(4, 1022, dtype=torch.bool)

    logits = model(a, b, mask, mask)

    labels = torch.tensor([0., 1., 0., 1.])

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels
    )

    loss.backward()

    assert torch.isfinite(loss)

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("model_id", ["E03", "E09", "E10"])
def test_reproducible_initialization(model_id):
    first = create_model(model_id, seed=42)
    second = create_model(model_id, seed=42)

    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)
