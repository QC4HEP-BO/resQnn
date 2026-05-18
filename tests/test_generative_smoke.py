#!/usr/bin/env python3
"""Fast smoke checks for the generative QRNN prototype."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loader import make_toy_showers
from models.generative import (
    QReservoirLayerEnergyModel,
    QReservoirLayerShapeModel,
    reconstruct_showers,
    sample_full_shower,
)


def assert_finite(name, tensor):
    assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf"


def test_generative_shapes_and_constraints():
    torch.manual_seed(7)
    np.random.seed(7)

    layer_sizes = [5, 4]
    data = make_toy_showers(n_samples=6, layer_sizes=layer_sizes, seed=7)
    incident = torch.tensor(data["incident_energies"], dtype=torch.float32)

    for shape in data["normalized_layer_shapes"]:
        assert np.allclose(shape.sum(axis=1), 1.0, atol=1e-5)

    energy_model = QReservoirLayerEnergyModel(
        n_layers=len(layer_sizes),
        latent_dim=2,
        n_qubits=4,
        n_reservoir_layers=1,
        hidden_dim=8,
        seed=7,
    )
    shape_model = QReservoirLayerShapeModel(
        layer_sizes=layer_sizes,
        latent_dim=2,
        n_qubits=4,
        n_reservoir_layers=1,
        hidden_dim=8,
        seed=17,
    )

    assert not any("reservoir_params" in name for name, _ in energy_model.named_parameters())
    assert not any("reservoir_params" in name for name, _ in shape_model.named_parameters())
    for _, buffer in energy_model.named_buffers():
        assert not buffer.requires_grad
    for _, buffer in shape_model.named_buffers():
        assert not buffer.requires_grad

    z_energy = torch.randn(len(incident), 2)
    e_layers, _, fractions = energy_model(incident, z_energy, return_parts=True)
    assert e_layers.shape == (len(incident), len(layer_sizes))
    assert torch.all(e_layers >= 0.0)
    assert torch.allclose(fractions.sum(dim=1), torch.ones(len(incident)), atol=1e-5)
    assert_finite("e_layers", e_layers)

    z_shape = torch.randn(len(incident), len(layer_sizes), 2)
    shapes = shape_model(incident, e_layers, z_shape)
    for layer_idx, shape in enumerate(shapes):
        assert shape.shape == (len(incident), layer_sizes[layer_idx])
        assert torch.all(shape >= 0.0)
        assert torch.allclose(shape.sum(dim=1), torch.ones(len(incident)), atol=1e-5)
        assert_finite(f"shape_{layer_idx}", shape)

    shower = reconstruct_showers(e_layers, shapes)
    assert shower.shape == (len(incident), sum(layer_sizes))
    assert_finite("shower", shower)

    gen_shower, gen_layers, _ = sample_full_shower(
        energy_model,
        shape_model,
        incident,
        latent_dim=2,
        device=torch.device("cpu"),
    )
    assert gen_shower.shape == (len(incident), sum(layer_sizes))
    assert gen_layers.shape == (len(incident), len(layer_sizes))
    assert_finite("gen_shower", gen_shower)
    assert_finite("gen_layers", gen_layers)


if __name__ == "__main__":
    test_generative_shapes_and_constraints()
    print("generative smoke checks passed")
