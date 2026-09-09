"""Data loading and preprocessing for generative CaloChallenge prototypes."""

import warnings

import h5py
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Union


LAYER_SIZES = {
    "dataset_1_photons": [8, 160, 190, 5, 5],                 # 368 voxels
    "dataset_1_pions": [8, 100, 100, 5, 150, 160, 10],        # 533 voxels
    "dataset_2": [144] * 45,                                  # 6480 voxels
    "dataset_3": [900] * 45,                                  # 40500 voxels
}
LAYER_SIZES["dataset_1"] = LAYER_SIZES["dataset_1_photons"]


# ------------------------------------------------------------------
# HDF5 reader (chunked, memory-efficient)
# ------------------------------------------------------------------

def load_hdf5(
    path: Union[str, Path],
    max_samples: int = 10_000,
    chunk_size: int = 1_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read showers and incident energies from a CaloChallenge HDF5 file.

    Args:
        path:        Path to .hdf5 file.
        max_samples: Maximum number of events to load.
        chunk_size:  Number of rows read per HDF5 chunk (controls RAM usage).

    Returns:
        showers:   (N, V) float32 array of voxel energies.
        energies:  (N,)   float32 array of incident particle energies in MeV.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    showers_list = []
    energies_list = []
    n_loaded = 0

    with h5py.File(path, "r") as f:
        n_total = f["showers"].shape[0]
        n_read = min(n_total, max_samples)

        for start in range(0, n_read, chunk_size):
            end = min(start + chunk_size, n_read)
            showers_list.append(f["showers"][start:end].astype(np.float32))
            energies_list.append(
                f["incident_energies"][start:end].astype(np.float32).squeeze()
            )
            n_loaded += end - start

    showers = np.concatenate(showers_list, axis=0)
    energies = np.concatenate(energies_list, axis=0)

    print(f"Loaded {n_loaded} events | shower shape: {showers.shape}")
    return showers, energies


def _split_layers(showers: np.ndarray, layer_sizes: List[int]) -> List[np.ndarray]:
    """Split flat voxel array into per-layer arrays."""
    n_voxels = showers.shape[1]
    total = int(sum(layer_sizes))
    if any(size <= 0 for size in layer_sizes):
        raise ValueError(f"All layer_sizes must be positive, got {layer_sizes}.")
    if total > n_voxels:
        raise ValueError(
            f"layer_sizes sum to {total} but the showers only have {n_voxels} "
            f"voxels. Slicing would produce empty layers. Pass the geometry of "
            f"the dataset you are actually loading (see loader.LAYER_SIZES)."
        )

    layers = []
    idx = 0
    for size in layer_sizes:
        layers.append(showers[:, idx : idx + size])
        idx += size
    # Remaining voxels go into one extra layer if geometry unknown. This is a
    # fallback, not a geometry: warn loudly so it is never mistaken for one.
    if idx < n_voxels:
        warnings.warn(
            f"layer_sizes cover {idx}/{n_voxels} voxels; the remaining "
            f"{n_voxels - idx} are lumped into a synthetic extra layer that "
            f"does not correspond to a calorimeter layer. Use the correct "
            f"geometry to get physically meaningful layer energies.",
            RuntimeWarning,
            stacklevel=2,
        )
        layers.append(showers[:, idx:])
    return layers


# ------------------------------------------------------------------
# Generative loader: raw showers -> layer energies + normalized shapes
# ------------------------------------------------------------------

def load_showers(
    path: str,
    max_samples: int = 10_000,
    layer_sizes: Optional[List[int]] = None,
    geometry=None,
    n_events: Optional[int] = None,
    chunk_size: int = 1_000,
    eps: float = 1e-8,
) -> dict:
    """
    Load one CaloChallenge HDF5 file for generative training.

    Expected keys:
      - incident_energies: (N, 1)
      - showers: (N, V)

    Returns a dictionary with raw showers, incident energies, per-layer arrays,
    layer energies, and normalized positive layer shapes.
    """
    if n_events is not None and n_events > 0:
        max_samples = n_events

    showers, incident_energies = load_hdf5(path, max_samples=max_samples, chunk_size=chunk_size)

    if geometry is not None:
        geometry.validate(total_voxels=showers.shape[1])
        layer_sizes = list(geometry.layer_sizes)
    elif layer_sizes is None:
        layer_sizes = LAYER_SIZES["dataset_1"]

    layers = _split_layers(showers, layer_sizes)
    layer_energies = np.stack([layer.sum(axis=1) for layer in layers], axis=1).astype(np.float32)

    normalized_layer_shapes = []
    for i, layer in enumerate(layers):
        denom = layer_energies[:, i : i + 1]
        shape = np.zeros_like(layer, dtype=np.float32)
        non_empty = denom[:, 0] > eps
        shape[non_empty] = layer[non_empty] / denom[non_empty]
        if np.any(~non_empty):
            shape[~non_empty] = 1.0 / layer.shape[1]
        normalized_layer_shapes.append(shape.astype(np.float32))

    result = {
        "showers": showers.astype(np.float32),
        "incident_energies": incident_energies.astype(np.float32),
        "layers": [layer.astype(np.float32) for layer in layers],
        "layer_energies": layer_energies,
        "normalized_layer_shapes": normalized_layer_shapes,
        "layer_sizes": [layer.shape[1] for layer in layers],
    }

    if geometry is not None:
        result.update(
            {
                "layer_coords": [coords.astype(np.float32) for coords in geometry.layer_coords],
                "geometry_metadata": dict(geometry.metadata),
                "bin_edges": geometry.bin_edges.astype(np.int64),
                "relevant_layers": geometry.relevant_layers.astype(np.int64),
            }
        )

    return result


def make_toy_showers(
    n_samples: int = 1_000,
    layer_sizes: Optional[List[int]] = None,
    seed: int = 42,
) -> dict:
    """
    Synthetic photon-like calorimeter data for debugging the generative pipeline.

    The toy showers are not a detector model. They preserve only the ingredients
    needed for this prototype: incident energy, layer energy fractions, sparse
    positive voxels, and layer-dependent shower widths.
    """
    rng = np.random.default_rng(seed)
    if layer_sizes is None:
        layer_sizes = LAYER_SIZES["dataset_1"]

    incident_energies = np.exp(rng.uniform(np.log(1e3), np.log(1e5), size=n_samples)).astype(np.float32)
    visible_fraction = np.clip(rng.normal(0.82, 0.08, size=n_samples), 0.25, 1.05)
    total_visible = visible_fraction * incident_energies
    fractions = rng.dirichlet(alpha=np.linspace(6.0, 2.0, len(layer_sizes)), size=n_samples)
    layer_energies = (total_visible[:, None] * fractions).astype(np.float32)

    layers = []
    normalized_layer_shapes = []
    for layer_idx, n_voxels in enumerate(layer_sizes):
        grid = np.linspace(-1.0, 1.0, n_voxels, dtype=np.float32)
        centers = rng.normal(0.0, 0.18 + 0.06 * layer_idx, size=n_samples)
        widths = rng.uniform(0.08 + 0.03 * layer_idx, 0.25 + 0.05 * layer_idx, size=n_samples)
        profiles = np.exp(-0.5 * ((grid[None, :] - centers[:, None]) / widths[:, None]) ** 2)
        profiles += 0.02 * rng.random((n_samples, n_voxels))
        mask = rng.random((n_samples, n_voxels)) > (0.55 - 0.08 * layer_idx)
        profiles *= mask
        profiles_sum = profiles.sum(axis=1, keepdims=True)
        empty = profiles_sum[:, 0] <= 0
        profiles[empty] = 1.0
        profiles_sum = profiles.sum(axis=1, keepdims=True)
        shapes = (profiles / profiles_sum).astype(np.float32)
        layer = (layer_energies[:, layer_idx : layer_idx + 1] * shapes).astype(np.float32)
        layers.append(layer)
        normalized_layer_shapes.append(shapes)

    showers = np.concatenate(layers, axis=1).astype(np.float32)
    return {
        "showers": showers,
        "incident_energies": incident_energies,
        "layers": layers,
        "layer_energies": layer_energies,
        "normalized_layer_shapes": normalized_layer_shapes,
        "layer_sizes": list(layer_sizes),
    }


def split_generative_data(
    data: dict,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[dict, dict, dict]:
    """Split the generative data dictionary into train/validation/test subsets."""
    rng = np.random.default_rng(seed)
    n_samples = data["showers"].shape[0]
    indices = rng.permutation(n_samples)
    n_test = int(test_size * n_samples)
    n_val = int(val_size * n_samples)
    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]

    def take(idx):
        subset = {
            "showers": data["showers"][idx],
            "incident_energies": data["incident_energies"][idx],
            "layers": [layer[idx] for layer in data["layers"]],
            "layer_energies": data["layer_energies"][idx],
            "normalized_layer_shapes": [shape[idx] for shape in data["normalized_layer_shapes"]],
            "layer_sizes": data["layer_sizes"],
        }
        for key in ("layer_coords", "geometry_metadata", "bin_edges", "relevant_layers"):
            if key in data:
                subset[key] = data[key]
        return subset

    return take(train_idx), take(val_idx), take(test_idx)
