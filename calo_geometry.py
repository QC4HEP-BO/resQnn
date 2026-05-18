"""CaloChallenge XML geometry utilities.

This module reads the official local CaloChallenge XML geometry through the
provided XMLHandler.py file. It does not modify or vendor geometry files.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


DATASET_GEOMETRY = {
    "dataset_1_photons": {
        "particle": "photon",
        "xml": "binning_dataset_1_photons.xml",
    },
    "dataset_1_pions": {
        "particle": "pion",
        "xml": "binning_dataset_1_pions.xml",
    },
    "dataset_2": {
        "particle": "electron",
        "xml": "binning_dataset_2.xml",
    },
    "dataset_3": {
        "particle": "electron",
        "xml": "binning_dataset_3.xml",
    },
}


COORDINATE_NAMES = {
    "alpharz": ["sin_alpha", "cos_alpha", "r_norm", "z_norm", "layer_norm"],
    "etaphi_rz": ["eta_norm", "sin_phi", "cos_phi", "r_norm", "z_norm", "layer_norm"],
}


def _load_xmlhandler(geometry_dir: Path):
    xmlhandler_path = geometry_dir / "XMLHandler.py"
    if not xmlhandler_path.exists():
        raise FileNotFoundError(
            f"XMLHandler.py not found in geometry_dir={geometry_dir}. "
            "Expected geometry/XMLHandler.py from the CaloChallenge repository."
        )

    spec = importlib.util.spec_from_file_location(
        "calochallenge_xmlhandler",
        str(xmlhandler_path),
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import XMLHandler.py from {xmlhandler_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.XMLHandler


def _resolve_xml_and_particle(
    geometry_dir: Path,
    dataset: str,
    geometry_xml: Optional[str],
    particle: Optional[str],
):
    if geometry_xml is not None:
        xml_path = Path(geometry_xml)
        if not xml_path.is_absolute():
            xml_path = geometry_dir / xml_path
        if particle is None:
            raise ValueError("--particle is required when --geometry-xml is provided.")
        return xml_path, particle

    if dataset not in DATASET_GEOMETRY:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Choose one of: {sorted(DATASET_GEOMETRY)}"
        )
    entry = DATASET_GEOMETRY[dataset]
    return geometry_dir / entry["xml"], entry["particle"]


def _load_z_norm(
    layer_z_file: Optional[str],
    relevant_layers: List[int],
    n_model_layers: int,
) -> np.ndarray:
    if layer_z_file is None:
        return np.array(
            [
                i / max(n_model_layers - 1, 1)
                for i in range(n_model_layers)
            ],
            dtype=np.float32,
        )

    path = Path(layer_z_file)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "z_centers" not in data:
        raise ValueError(f"{path} must contain a 'z_centers' list.")

    z_centers = np.asarray(data["z_centers"], dtype=np.float32)
    if z_centers.ndim != 1:
        raise ValueError("'z_centers' must be a one-dimensional list.")

    if len(z_centers) == n_model_layers:
        selected = z_centers
    elif len(z_centers) > max(relevant_layers):
        selected = z_centers[np.asarray(relevant_layers, dtype=np.int64)]
    else:
        raise ValueError(
            "z_centers length must match n_model_layers or cover physical layer ids."
        )

    z_min = float(np.min(selected))
    z_max = float(np.max(selected))
    if np.isclose(z_max, z_min):
        return np.zeros_like(selected, dtype=np.float32)
    return ((selected - z_min) / (z_max - z_min)).astype(np.float32)


@dataclass
class CaloChallengeGeometry:
    dataset: str
    particle: str
    xml_path: Path
    coordinate_mode: str
    bin_edges: np.ndarray
    relevant_layers: np.ndarray
    layer_sizes: List[int]
    layer_coords: List[np.ndarray]
    voxel_layer_id: np.ndarray
    voxel_physical_layer_id: np.ndarray
    voxel_local_index: np.ndarray
    voxel_r: np.ndarray
    voxel_alpha: np.ndarray
    voxel_eta: np.ndarray
    voxel_phi: np.ndarray
    voxel_z_norm: np.ndarray
    metadata: Dict = field(default_factory=dict)

    @classmethod
    def from_xml(
        cls,
        geometry_dir: str,
        dataset: str,
        coordinate_mode: str,
        geometry_xml: Optional[str] = None,
        particle: Optional[str] = None,
        layer_z_file: Optional[str] = None,
    ) -> "CaloChallengeGeometry":
        if coordinate_mode not in COORDINATE_NAMES:
            raise ValueError(
                f"Unknown coordinate_mode '{coordinate_mode}'. "
                f"Choose one of {sorted(COORDINATE_NAMES)}."
            )

        geometry_dir_path = Path(geometry_dir)
        if not geometry_dir_path.exists():
            raise FileNotFoundError(
                f"Geometry directory not found: {geometry_dir_path}. "
                "Expected local CaloChallenge geometry files."
            )

        xml_path, particle_name = _resolve_xml_and_particle(
            geometry_dir_path,
            dataset,
            geometry_xml,
            particle,
        )
        if not xml_path.exists():
            raise FileNotFoundError(f"Geometry XML not found: {xml_path}")

        XMLHandler = _load_xmlhandler(geometry_dir_path)
        xml = XMLHandler(particle_name, filename=str(xml_path))

        bin_edges = np.asarray(xml.GetBinEdges(), dtype=np.int64)
        relevant_layers = np.asarray(xml.GetRelevantLayers(), dtype=np.int64)
        eta_all_layers, phi_all_layers = xml.GetEtaPhiAllLayers()

        layer_sizes = [
            int(xml.r_bins[layer] * xml.a_bins[layer])
            for layer in relevant_layers
        ]
        z_norm_per_model_layer = _load_z_norm(
            layer_z_file,
            relevant_layers.tolist(),
            len(relevant_layers),
        )

        max_r = max(
            [
                max(xml.r_midvalue[layer]) if len(xml.r_midvalue[layer]) else 0.0
                for layer in relevant_layers
            ]
            or [1.0]
        )
        if np.isclose(max_r, 0.0):
            max_r = 1.0

        eta_concat = np.concatenate(
            [
                np.asarray(eta_all_layers[layer], dtype=np.float32)
                for layer in relevant_layers
            ]
        )
        max_abs_eta = float(np.max(np.abs(eta_concat))) if eta_concat.size else 1.0
        if np.isclose(max_abs_eta, 0.0):
            max_abs_eta = 1.0

        layer_coords = []
        voxel_layer_id = []
        voxel_physical_layer_id = []
        voxel_local_index = []
        voxel_r = []
        voxel_alpha = []
        voxel_eta = []
        voxel_phi = []
        voxel_z_norm = []

        for model_layer_idx, physical_layer_id in enumerate(relevant_layers.tolist()):
            n_r = int(xml.r_bins[physical_layer_id])
            n_alpha = int(xml.a_bins[physical_layer_id])
            coords_this_layer = []
            local_index = 0
            layer_norm = model_layer_idx / max(len(relevant_layers) - 1, 1)
            z_norm = float(z_norm_per_model_layer[model_layer_idx])

            for alpha_idx in range(n_alpha):
                for r_idx in range(n_r):
                    r_center = float(xml.r_midvalue[physical_layer_id][r_idx])
                    alpha_center = float(
                        xml.alphaListPerLayer[physical_layer_id][r_idx][alpha_idx]
                    )
                    eta_center = float(
                        np.asarray(eta_all_layers[physical_layer_id])[local_index]
                    )
                    phi_center = float(
                        np.asarray(phi_all_layers[physical_layer_id])[local_index]
                    )
                    r_norm = r_center / max_r

                    if coordinate_mode == "alpharz":
                        coord = [
                            np.sin(alpha_center),
                            np.cos(alpha_center),
                            r_norm,
                            z_norm,
                            layer_norm,
                        ]
                    else:
                        coord = [
                            eta_center / max_abs_eta,
                            np.sin(phi_center),
                            np.cos(phi_center),
                            r_norm,
                            z_norm,
                            layer_norm,
                        ]

                    coords_this_layer.append(coord)
                    voxel_layer_id.append(model_layer_idx)
                    voxel_physical_layer_id.append(physical_layer_id)
                    voxel_local_index.append(local_index)
                    voxel_r.append(r_center)
                    voxel_alpha.append(alpha_center)
                    voxel_eta.append(eta_center)
                    voxel_phi.append(phi_center)
                    voxel_z_norm.append(z_norm)
                    local_index += 1

            layer_coords.append(np.asarray(coords_this_layer, dtype=np.float32))

        metadata = {
            "coordinate_names": COORDINATE_NAMES[coordinate_mode],
            "z_norm_note": (
                "z_norm is a normalized longitudinal coordinate. Without "
                "layer_z_file it is derived from CaloChallenge layer order, "
                "not detector z in mm."
            ),
            "geometry_dir": str(geometry_dir_path),
            "layer_z_file": layer_z_file,
        }

        geom = cls(
            dataset=dataset,
            particle=particle_name,
            xml_path=xml_path,
            coordinate_mode=coordinate_mode,
            bin_edges=bin_edges,
            relevant_layers=relevant_layers,
            layer_sizes=layer_sizes,
            layer_coords=layer_coords,
            voxel_layer_id=np.asarray(voxel_layer_id, dtype=np.int64),
            voxel_physical_layer_id=np.asarray(voxel_physical_layer_id, dtype=np.int64),
            voxel_local_index=np.asarray(voxel_local_index, dtype=np.int64),
            voxel_r=np.asarray(voxel_r, dtype=np.float32),
            voxel_alpha=np.asarray(voxel_alpha, dtype=np.float32),
            voxel_eta=np.asarray(voxel_eta, dtype=np.float32),
            voxel_phi=np.asarray(voxel_phi, dtype=np.float32),
            voxel_z_norm=np.asarray(voxel_z_norm, dtype=np.float32),
            metadata=metadata,
        )
        geom.validate()
        return geom

    @property
    def coordinate_names(self) -> List[str]:
        return COORDINATE_NAMES[self.coordinate_mode]

    @property
    def coord_dim(self) -> int:
        return len(self.coordinate_names)

    @property
    def total_voxels(self) -> int:
        return int(sum(self.layer_sizes))

    @property
    def voxel_coords(self) -> np.ndarray:
        if not self.layer_coords:
            return np.zeros((0, self.coord_dim), dtype=np.float32)
        return np.concatenate(self.layer_coords, axis=0).astype(np.float32)

    def validate(self, total_voxels: Optional[int] = None) -> None:
        if self.coordinate_mode not in COORDINATE_NAMES:
            raise ValueError(f"Invalid coordinate_mode: {self.coordinate_mode}")

        if len(self.bin_edges) < 2:
            raise ValueError("bin_edges must contain at least two entries.")
        if len(self.relevant_layers) != len(self.layer_sizes):
            raise ValueError("relevant_layers and layer_sizes length mismatch.")
        if any(size <= 0 for size in self.layer_sizes):
            raise ValueError(f"All layer_sizes must be positive, got {self.layer_sizes}")
        if int(self.bin_edges[-1]) != self.total_voxels:
            raise ValueError(
                f"bin_edges[-1]={int(self.bin_edges[-1])} does not match "
                f"sum(layer_sizes)={self.total_voxels}."
            )
        if len(self.layer_coords) != len(self.layer_sizes):
            raise ValueError("layer_coords and layer_sizes length mismatch.")

        for layer_idx, (coords, size) in enumerate(zip(self.layer_coords, self.layer_sizes)):
            if coords.shape != (size, self.coord_dim):
                raise ValueError(
                    f"layer_coords[{layer_idx}] has shape {coords.shape}, "
                    f"expected {(size, self.coord_dim)}."
                )
            if not np.isfinite(coords).all():
                raise ValueError(f"layer_coords[{layer_idx}] contains NaN or Inf.")

        coords_all = self.voxel_coords
        if coords_all.shape != (self.total_voxels, self.coord_dim):
            raise ValueError(
                f"voxel_coords shape {coords_all.shape} inconsistent with "
                f"total_voxels={self.total_voxels}, coord_dim={self.coord_dim}."
            )
        if not np.isfinite(coords_all).all():
            raise ValueError("voxel_coords contains NaN or Inf.")
        if total_voxels is not None and int(total_voxels) != self.total_voxels:
            raise ValueError(
                f"Input showers have {total_voxels} voxels, but geometry expects "
                f"{self.total_voxels}."
            )

    def dump_geometry(self, output_dir) -> None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        coords = self.voxel_coords

        coord_stats = {}
        for idx, name in enumerate(self.coordinate_names):
            values = coords[:, idx]
            coord_stats[name] = {
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "mean": float(np.mean(values)),
            }

        summary = {
            "dataset": self.dataset,
            "particle": self.particle,
            "xml_path": str(self.xml_path),
            "coordinate_mode": self.coordinate_mode,
            "total_voxels": self.total_voxels,
            "n_model_layers": len(self.layer_sizes),
            "relevant_layers": self.relevant_layers.astype(int).tolist(),
            "layer_sizes": [int(x) for x in self.layer_sizes],
            "bin_edges": self.bin_edges.astype(int).tolist(),
            "coord_dim": self.coord_dim,
            "coordinate_names": self.coordinate_names,
            "coordinate_stats": coord_stats,
            "z_norm_note": self.metadata["z_norm_note"],
        }

        with open(output_path / "geometry_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        np.savez(
            output_path / "geometry_arrays.npz",
            layer_sizes=np.asarray(self.layer_sizes, dtype=np.int64),
            bin_edges=self.bin_edges.astype(np.int64),
            relevant_layers=self.relevant_layers.astype(np.int64),
            voxel_layer_id=self.voxel_layer_id,
            voxel_physical_layer_id=self.voxel_physical_layer_id,
            voxel_local_index=self.voxel_local_index,
            voxel_r=self.voxel_r,
            voxel_alpha=self.voxel_alpha,
            voxel_eta=self.voxel_eta,
            voxel_phi=self.voxel_phi,
            voxel_z_norm=self.voxel_z_norm,
            voxel_coords=coords,
        )

        with open(output_path / "layer_sizes.txt", "w", encoding="utf-8") as f:
            for size in self.layer_sizes:
                f.write(f"{int(size)}\n")
