#!/usr/bin/env python3
"""Geometry and coordinate-aware model smoke tests."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calo_geometry import CaloChallengeGeometry
from loader import load_showers
from models.generative import QReservoirCoordinateShapeModel, QReservoirLayerEnergyModel
from train_generative import apply_event_limit, parse_args


def test_geometry_from_xml_modes_and_dump():
    for mode, dim in (("alpharz", 5), ("etaphi_rz", 6)):
        geom = CaloChallengeGeometry.from_xml(
            geometry_dir=str(ROOT / "geometry"),
            dataset="dataset_1_photons",
            coordinate_mode=mode,
        )
        geom.validate()
        assert geom.coord_dim == dim
        assert int(geom.bin_edges[-1]) == sum(geom.layer_sizes)
        assert geom.voxel_coords.shape == (sum(geom.layer_sizes), dim)
        assert np.isfinite(geom.voxel_coords).all()
        for coords, size in zip(geom.layer_coords, geom.layer_sizes):
            assert coords.shape == (size, dim)

    out_dir = Path("/tmp/matteo/geometry_unit_dump")
    geom.dump_geometry(out_dir)
    assert (out_dir / "geometry_summary.json").exists()
    assert (out_dir / "geometry_arrays.npz").exists()
    assert (out_dir / "layer_sizes.txt").exists()
    with open(out_dir / "geometry_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["total_voxels"] == sum(geom.layer_sizes)


def test_loader_geometry_and_n_events():
    geom = CaloChallengeGeometry.from_xml(
        geometry_dir=str(ROOT / "geometry"),
        dataset="dataset_1_photons",
        coordinate_mode="alpharz",
    )
    path = Path("/tmp/matteo/geometry_loader_test.hdf5")
    rng = np.random.default_rng(12)
    with h5py.File(path, "w") as f:
        f.create_dataset("incident_energies", data=np.linspace(1000, 4000, 4, dtype=np.float32).reshape(-1, 1))
        f.create_dataset("showers", data=rng.random((4, geom.total_voxels), dtype=np.float32))

    data = load_showers(str(path), max_samples=4, geometry=geom, n_events=2)
    assert data["showers"].shape == (2, geom.total_voxels)
    assert data["layer_sizes"] == geom.layer_sizes
    assert "layer_coords" in data
    assert len(data["layer_coords"]) == len(geom.layer_sizes)


def test_nEv_overrides_max_samples():
    old_argv = sys.argv[:]
    try:
        sys.argv = ["train_generative.py", "--max-samples", "100", "--nEv", "7"]
        args = apply_event_limit(parse_args())
        assert args.max_samples == 7
    finally:
        sys.argv = old_argv


def test_coordinate_shape_model_outputs_normalized_shapes():
    geom = CaloChallengeGeometry.from_xml(
        geometry_dir=str(ROOT / "geometry"),
        dataset="dataset_1_photons",
        coordinate_mode="alpharz",
    )
    layer_sizes = geom.layer_sizes[:2]
    layer_coords = [torch.tensor(coords, dtype=torch.float32) for coords in geom.layer_coords[:2]]
    incident = torch.tensor([1000.0, 2000.0], dtype=torch.float32)

    energy_model = QReservoirLayerEnergyModel(
        n_layers=len(layer_sizes),
        latent_dim=1,
        n_qubits=3,
        n_reservoir_layers=1,
        hidden_dim=8,
    )
    shape_model = QReservoirCoordinateShapeModel(
        layer_sizes=layer_sizes,
        coord_dim=geom.coord_dim,
        latent_dim=1,
        n_qubits=3,
        n_reservoir_layers=1,
        hidden_dim=8,
        coord_hidden_dim=8,
    )
    z_energy = torch.randn(len(incident), 1)
    e_layers = energy_model(incident, z_energy)
    z_shape = torch.randn(len(incident), len(layer_sizes), 1)
    shapes = shape_model(incident, e_layers, z_shape, layer_coords)

    for shape, size in zip(shapes, layer_sizes):
        assert shape.shape == (len(incident), size)
        assert torch.isfinite(shape).all()
        assert torch.all(shape >= 0)
        assert torch.allclose(shape.sum(dim=1), torch.ones(len(incident)), atol=1e-5)

    assert not any("reservoir_params" in name for name, _ in shape_model.named_parameters())


if __name__ == "__main__":
    test_geometry_from_xml_modes_and_dump()
    test_loader_geometry_and_n_events()
    test_nEv_overrides_max_samples()
    test_coordinate_shape_model_outputs_normalized_shapes()
    print("geometry and coordinate model checks passed")
