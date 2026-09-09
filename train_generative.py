#!/usr/bin/env python3
"""
train_generative.py — QRNN/QRC proof-of-concept for fast calorimeter simulation.

This entry point trains a conditional generative model:
  E_inc + z_E -> EncoderQReservoirDecoder -> layer energies
  E_inc + E_layer_l + layer_id + z_l -> EncoderQReservoirDecoder -> shape_l
  E_layer_l * shape_l -> generated voxel energies
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
from scipy.spatial.distance import jensenshannon

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from calo_geometry import CaloChallengeGeometry, DATASET_GEOMETRY
from loader import LAYER_SIZES, load_showers, make_toy_showers, split_generative_data
from models.generative import (
    QReservoirLayerEnergyModel,
    QReservoirLayerShapeModel,
    QReservoirCoordinateShapeModel,
    energy_score_loss,
    layer_energy_loss,
    reconstruct_showers,
    sample_full_shower,
    sample_full_shower_coordinate,
    shape_cross_entropy,
)
MIN_EVENTS = 7


def parse_layer_sizes(value: str) -> List[int]:
    if value in LAYER_SIZES:
        # Copy: the caller must not be able to mutate the module-level preset.
        return list(LAYER_SIZES[value])
    sizes = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not sizes:
        raise ValueError(
            f"Could not parse --layer-sizes '{value}'. Use one of "
            f"{sorted(LAYER_SIZES)} or a comma-separated list of positive ints."
        )
    if any(size <= 0 for size in sizes):
        raise ValueError(f"--layer-sizes must be positive, got {sizes}.")
    return sizes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generative QRNN/QRC calorimeter prototype",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-path", type=str, default=None, help="CaloChallenge photon HDF5 file.")
    p.add_argument("--demo", action="store_true", help="Use synthetic calorimeter-like data.")
    p.add_argument("--max-samples", type=int, default=512)
    p.add_argument("--nEv", "--n-events", dest="n_events", type=int, default=-1, help="Number of events to use; overrides --max-samples when >0.")
    p.add_argument("--layer-sizes", type=str, default="dataset_1", help=f"One of {sorted(LAYER_SIZES)}, or a comma-separated list.")
    p.add_argument("--dataset", choices=sorted(DATASET_GEOMETRY), default="dataset_1_photons", help="CaloChallenge XML geometry preset.")
    p.add_argument("--geometry-dir", type=str, default="geometry", help="Directory containing XMLHandler.py and XML files.")
    p.add_argument("--geometry-xml", type=str, default=None, help="Optional XML path overriding --dataset. Requires --particle.")
    p.add_argument("--particle", type=str, default=None, help="Particle name used with --geometry-xml.")
    p.add_argument("--geometry-coordinates", choices=["etaphi_rz", "alpharz"], default="alpharz", help="Coordinate representation for coordinate-aware shapes.")
    p.add_argument("--shape-model", choices=["flat", "coordinate"], default="flat", help="Shape generator architecture.")
    p.add_argument("--dump-geometry", action="store_true", help="Dump loaded XML geometry into output_dir/geometry_dump.")
    p.add_argument("--layer-z-file", type=str, default=None, help="Optional JSON file with z_centers for layer depth.")
    p.add_argument("--backend", choices=["simulation", "lightning", "ibmq"], default="simulation")
    p.add_argument("--ibmq-backend", type=str, default="ibm_nairobi")
    p.add_argument("--ibmq-token", type=str, default=None)
    p.add_argument("--n-qubits", type=int, default=16)
    p.add_argument("--n-layers-reservoir", type=int, default=4)
    p.add_argument("--n-shots", type=int, default=None)
    p.add_argument("--latent-dim", type=int, default=4)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--stage", choices=["both", "energy", "shape"], default="both")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--output-dir", type=str, default="results_generative")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise-mode", choices=["pre", "post"], default="pre", help="Where the latent noise enters: 'pre' through the quantum reservoir (original), 'post' concatenated to the reservoir features (shares one quantum pass across an ensemble).")
    p.add_argument("--loss", choices=["regression", "regression-with-lambda", "energy-score"], default="regression", help="Energy-stage objective. 'regression' is minimised by the conditional mean and collapses the noise; 'regression-with-lambda' is the same loss with the fraction and variance weights exposed ('regression' is the special case 0.2 / 0.0); 'energy-score' is a strictly proper scoring rule.")
    p.add_argument("--lambda-fraction", type=float, default=0.2, help="Weight of the layer-fraction term. Used by --loss regression-with-lambda.")
    p.add_argument("--lambda-variance", type=float, default=0.0, help="Weight of the one-sided variance term, which penalises the generator only for being too narrow. It acts on the variance pooled over layers and energies, hence on the marginal spread, not the conditional one.")
    p.add_argument("--energy-score-samples", type=int, default=2, help="Ensemble members per event for the energy score. 2 already gives an unbiased estimator.")
    p.add_argument("--energy-score-beta", type=float, default=1.0, help="Exponent of the energy score, must be in (0, 2).")
    p.add_argument("--lambda-total-score", type=float, default=0.0, help="Weight of an extra energy score on the TOTAL deposited energy. The score on the layer vector is dominated by the layer fractions, so the total gets a weak signal; this gives it a dedicated one.")
    p.add_argument("--lambda-voxel", type=float, default=0.2)
    p.add_argument("--energy-scale", type=float, default=12.0, help="Divisor applied to log1p(E) when building conditioning features.")
    p.add_argument("--max-visible-fraction", type=float, default=1.2, help="Hard ceiling on E_deposited/E_incident. Events above it cannot be represented.")
    p.add_argument("--energy-noise-scale", type=float, default=1.0, help="Std multiplier for z_energy during training and sampling.")
    p.add_argument("--shape-noise-scale", type=float, default=1.0, help="Std multiplier for z_shape during training and sampling.")
    p.add_argument("--energy-sampling-sigma", type=float, default=0.0, help="Optional log-normal jitter applied to generated layer energies at sampling time.")
    p.add_argument("--shape-temperature", type=float, default=1.0, help="Sampling temperature for normalized shape probabilities. <1 sharper, >1 flatter.")
    p.add_argument("--active-threshold-rel", type=float, default=1e-3, help="Relative active-voxel threshold times event mean voxel energy.")
    p.add_argument("--active-threshold-abs", type=float, default=1e-8, help="Absolute floor for active-voxel threshold.")
    p.add_argument("--eval-samples", type=int, default=128)
    return p.parse_args()


def apply_event_limit(args: argparse.Namespace) -> argparse.Namespace:
    if args.n_events is not None and args.n_events > 0:
        args.max_samples = args.n_events
    return args

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_torch_data(data: Dict, device: torch.device) -> Dict:
    result = {
        "showers": torch.tensor(data["showers"], dtype=torch.float32, device=device),
        "incident_energies": torch.tensor(data["incident_energies"], dtype=torch.float32, device=device),
        "layer_energies": torch.tensor(data["layer_energies"], dtype=torch.float32, device=device),
        "normalized_layer_shapes": [
            torch.tensor(shape, dtype=torch.float32, device=device)
            for shape in data["normalized_layer_shapes"]
        ],
        "layer_sizes": data["layer_sizes"],
    }
    if "layer_coords" in data:
        result["layer_coords"] = [
            torch.tensor(coords, dtype=torch.float32, device=device)
            for coords in data["layer_coords"]
        ]
    return result


def batch_indices(n_samples: int, batch_size: int, rng: np.random.Generator) -> List[np.ndarray]:
    indices = rng.permutation(n_samples)
    return [indices[i : i + batch_size] for i in range(0, n_samples, batch_size)]


def save_hdf5(
    path: Path,
    incident_energy: np.ndarray,
    generated_showers: np.ndarray,
    generated_layer_energies: np.ndarray,
) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("incident_energies", data=incident_energy.reshape(-1, 1).astype(np.float32))
        f.create_dataset("generated_showers", data=generated_showers.astype(np.float32))
        f.create_dataset("generated_layer_energies", data=generated_layer_energies.astype(np.float32))
        # Compatibility alias for CaloChallenge-like readers expecting "showers".
        f.create_dataset("showers", data=generated_showers.astype(np.float32))


def active_voxel_counts_np(showers: np.ndarray, rel_threshold: float, abs_threshold: float) -> np.ndarray:
    mean_energy = showers.sum(axis=1, keepdims=True) / max(showers.shape[1], 1)
    threshold = np.maximum(abs_threshold, rel_threshold * mean_energy)
    return (showers > threshold).sum(axis=1)


def active_voxel_counts_torch(showers: torch.Tensor, rel_threshold: float, abs_threshold: float) -> torch.Tensor:
    mean_energy = showers.sum(dim=1, keepdim=True) / max(showers.shape[1], 1)
    threshold = torch.clamp(rel_threshold * mean_energy, min=abs_threshold)
    return (showers > threshold).float().sum(dim=1)

def reduced_chi2(hist_true: np.ndarray, hist_gen: np.ndarray) -> float:
    
    hist_true = np.asarray(hist_true, dtype=np.float64)
    hist_gen = np.asarray(hist_gen, dtype=np.float64)

    n_true = hist_true.sum()
    n_gen = hist_gen.sum()
    if n_true <= 0 or n_gen <= 0:
        return float("nan")

    scale = n_true / n_gen
    hist_gen_scaled = hist_gen * scale
    variance = hist_true + (scale ** 2) * hist_gen
    # Bins where both histograms are empty carry no information and no variance.
    full_bins = variance > 0
    ndf = int(np.sum(full_bins)) - 1
    if ndf <= 0:
        return float("nan")

    chi2 = np.sum(
        (hist_gen_scaled[full_bins] - hist_true[full_bins]) ** 2 / variance[full_bins]
    )
    return float(chi2 / ndf)

def jsd_histograms(
    values_true: np.ndarray,
    values_hat: np.ndarray,
) -> float:
    #Returns the Jensen Shannon distance (square root of divergence)
    values_true = np.asarray(values_true, dtype=np.float64)
    values_hat = np.asarray(values_hat, dtype=np.float64)
    sum_true = values_true.sum()
    sum_hat = values_hat.sum()
    if sum_true <= 0 or sum_hat <= 0:
        return float("nan")
    p = values_true / sum_true
    q = values_hat / sum_hat
    return float(jensenshannon(p, q, base=2))

def box_statistics(ax, jsd: float, chi: float) -> None:
    #Writes chi^2/ndf and JSD in a box  
    chi_stat = rf"$\chi^2_{{red}}$ = {chi:.3f}"
    JSD_stat = f"JSD = {jsd:.4f}"
    label = chi_stat + "\n" + JSD_stat
    ax.text(
        0.97, 0.97, label,
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7, edgecolor="gray"),
    )

def plot_validation(
    out_dir: Path,
    incident: np.ndarray,
    showers_true: np.ndarray,
    showers_hat: np.ndarray,
    layer_e_true: np.ndarray,
    layer_e_hat: np.ndarray,
    layer_sizes: List[int],
    active_threshold_rel: float = 1e-3,
    active_threshold_abs: float = 1e-8,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_true = layer_e_true.sum(axis=1)
    total_hat = layer_e_hat.sum(axis=1)
    frac_true = layer_e_true / np.clip(total_true[:, None], 1e-8, None)
    frac_hat = layer_e_hat / np.clip(total_hat[:, None], 1e-8, None)

    plt.figure(figsize=(6, 5))
    plt.scatter(incident, total_true, s=10, alpha=0.5, label="true")
    plt.scatter(incident, total_hat, s=10, alpha=0.5, label="generated")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Incident energy")
    plt.ylabel("Total deposited energy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "incident_vs_total_energy.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 5))
    bins = np.linspace(np.log1p(np.concatenate([total_true, total_hat])).min(), np.log1p(np.concatenate([total_true, total_hat])).max(), 50)
    plt.hist(np.log1p(total_true), bins=bins, alpha=0.6, density=True, label="true")
    plt.hist(np.log1p(total_hat), bins=bins, alpha=0.6, density=True, label="generated")
    plt.xlabel("log1p(total deposited energy)")
    plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "total_energy_hist.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4))
    x = np.arange(layer_e_true.shape[1])
    plt.errorbar(x - 0.05, frac_true.mean(axis=0), yerr=frac_true.std(axis=0), fmt="o", label="true")
    plt.errorbar(x + 0.05, frac_hat.mean(axis=0), yerr=frac_hat.std(axis=0), fmt="o", label="generated")
    plt.xlabel("Layer")
    plt.ylabel("Layer energy fraction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "layer_energy_fractions.png", dpi=160)
    plt.close()

    positive_true = showers_true[showers_true > 0]
    positive_hat = showers_hat[showers_hat > 0]
    fig, ax = plt.subplots(figsize=(6, 5))
    bins = np.linspace(
        np.log10(np.clip(np.concatenate([positive_true, positive_hat]), 1e-8, None)).min(),
        np.log10(np.clip(np.concatenate([positive_true, positive_hat]), 1e-8, None)).max(),
        60,
    )
    true_hist, _ = np.histogram(np.log10(np.clip(positive_true, 1e-8, None)),bins=bins)
    gen_hist, _ = np.histogram(np.log10(np.clip(positive_hat, 1e-8, None)),bins=bins)
    chi2_red = reduced_chi2(true_hist, gen_hist)
    jsd = jsd_histograms(true_hist, gen_hist)
    ax.hist(np.log10(np.clip(positive_true, 1e-8, None)), bins=bins, alpha=0.6, density=True, label="true")
    ax.hist(np.log10(np.clip(positive_hat, 1e-8, None)), bins=bins, alpha=0.6, density=True, label="generated")
    ax.set_xlabel("log10(voxel energy)")
    ax.set_ylabel("density")
    box_statistics(ax, jsd, chi2_red)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "voxel_energy_log_hist.png", dpi=160)
    plt.close()

    active_true = active_voxel_counts_np(showers_true, active_threshold_rel, active_threshold_abs)
    active_hat = active_voxel_counts_np(showers_hat, active_threshold_rel, active_threshold_abs)
    lo = int(min(active_true.min(), active_hat.min()))
    hi = int(max(active_true.max(), active_hat.max()))
    bins = np.arange(lo - 0.5, hi + 1.5, 1.0)
    plt.figure(figsize=(6, 5))
    plt.hist(active_true, bins=bins, alpha=0.6, density=True, label="true")
    plt.hist(active_hat, bins=bins, alpha=0.6, density=True, label="generated")
    plt.xlabel("Active voxels")
    plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "active_voxels.png", dpi=160)
    plt.close()

    layer_dir = out_dir / "voxel_energy_loh_hist_foreach_layer"
    layer_dir.mkdir(parents=True, exist_ok=True)
    bin_edges=[0]
    for size in layer_sizes:
        bin_edges.append(bin_edges[-1] + size)
    for layer_idx, size in enumerate(layer_sizes):
        start, end = bin_edges[layer_idx], bin_edges[layer_idx + 1]
        layer_true = showers_true[:, start:end]
        layer_hat = showers_hat[:, start:end]
        positive_true = layer_true[layer_true > 0]
        positive_hat = layer_hat[layer_hat > 0]
        if positive_true.size == 0 and positive_hat.size == 0:
            continue
        combined = np.concatenate([np.clip(positive_true, 1e-8, None),np.clip(positive_hat, 1e-8, None),])
        bins = np.linspace(np.log10(combined).min(), np.log10(combined).max(), 60)
        true_layer_hist, _ = np.histogram(
            np.log10(np.clip(positive_true, 1e-8, None)),bins=bins
        )
        gen_layer_hist, _ = np.histogram(
            np.log10(np.clip(positive_hat, 1e-8, None)),bins=bins
        )
        chi2_red_layer = reduced_chi2(true_layer_hist, gen_layer_hist)
        jsd = jsd_histograms(true_layer_hist, gen_layer_hist)
        fig, ax = plt.subplots(figsize=(6, 5))
        if positive_true.size > 0:
            ax.hist(np.log10(np.clip(positive_true, 1e-8, None)),bins=bins, alpha=0.6, density=True, label="true",)
        if positive_hat.size > 0:
            ax.hist(np.log10(np.clip(positive_hat, 1e-8, None)),bins=bins, alpha=0.6, density=True, label="generated",)
        ax.set_xlabel("log10(voxel energy)")
        ax.set_ylabel("density")
        ax.set_title(rf"Layer {layer_idx} ({size} voxels)")
        box_statistics(ax, jsd, chi2_red_layer)
        ax.legend()
        fig.tight_layout()
        fig.savefig(layer_dir / f"voxel_energy_log_hist_layer{layer_idx}.png", dpi=160)
        plt.close()


def backend_to_qml_device(backend: str) -> str:
    if backend == "simulation":
        return "default.qubit"
    if backend == "lightning":
        return "lightning.qubit"
    if backend == "ibmq":
        raise ValueError(
            "Direct hardware training is intentionally disabled. Use simulation "
            "for training, then run small shot-based or hardware validation jobs."
        )
    raise ValueError(f"Unknown backend: {backend}")


@torch.no_grad()
def evaluate_energy_model(
    model: QReservoirLayerEnergyModel,
    data: Dict,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, float]:
    n = min(args.eval_samples, data["incident_energies"].shape[0])
    incident = data["incident_energies"][:n]
    true_layers = data["layer_energies"][:n]
    noise = args.energy_noise_scale * torch.randn(n, args.latent_dim, device=device)
    pred_layers = model(incident, noise)
    _, parts = layer_energy_loss(true_layers, pred_layers)
    return {"energy_" + key: value for key, value in parts.items()}


def train_layer_energy_model(
    model: QReservoirLayerEnergyModel,
    train: Dict,
    val: Dict,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> List[Dict[str, float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    history = []

    loss_kind = getattr(args, "loss", "regression")
    use_energy_score = loss_kind == "energy-score"
    if loss_kind == "regression-with-lambda":
        lambda_fraction = getattr(args, "lambda_fraction", 0.2)
        lambda_variance = getattr(args, "lambda_variance", 0.0)
    else:
        lambda_fraction, lambda_variance = 0.2, 0.0
    if not use_energy_score:
        print(f"[loss] {loss_kind}: lambda_fraction={lambda_fraction}, "
              f"lambda_variance={lambda_variance}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        parts_epoch = []
        for idx in tqdm(
            batch_indices(train["incident_energies"].shape[0], args.batch_size, rng),
            desc=f"energy {epoch}/{args.epochs}",
            unit="batch",
        ):
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            incident = train["incident_energies"][idx_t]
            true_layers = train["layer_energies"][idx_t]

            if use_energy_score:
                noises = args.energy_noise_scale * torch.randn(
                    len(idx), args.energy_score_samples, args.latent_dim, device=device
                )
                samples = model.forward_many(incident, noises)
                loss = energy_score_loss(
                    torch.log1p(samples),
                    torch.log1p(true_layers),
                    beta=args.energy_score_beta,
                )
                lambda_total = getattr(args, "lambda_total_score", 0.0)
                if lambda_total > 0.0:
                    loss = loss + lambda_total * energy_score_loss(
                        torch.log1p(samples.sum(dim=-1, keepdim=True)),
                        torch.log1p(true_layers.sum(dim=-1, keepdim=True)),
                        beta=args.energy_score_beta,
                    )
                with torch.no_grad():
                    _, reference = layer_energy_loss(true_layers, samples[:, 0])
                parts = {"loss": float(loss.detach().cpu()), **{
                    key: value for key, value in reference.items() if key != "loss"
                }}
            else:
                noise = args.energy_noise_scale * torch.randn(len(idx), args.latent_dim, device=device)
                pred_layers = model(incident, noise)
                # 'regression' e' il caso particolare (0.2, 0.0), quindi i due
                # rami usano la stessa funzione e restano confrontabili.
                loss, parts = layer_energy_loss(
                    true_layers, pred_layers,
                    lambda_fraction=lambda_fraction, lambda_variance=lambda_variance,
                )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            parts_epoch.append(parts)

        mean_parts = {key: float(np.mean([p[key] for p in parts_epoch])) for key in parts_epoch[0]}
        mean_parts.update(evaluate_energy_model(model, val, args, device))
        mean_parts["epoch"] = epoch
        history.append(mean_parts)
        print(
            f"[energy epoch {epoch}] loss={mean_parts['loss']:.4f} "
            f"val_log_layer={mean_parts['energy_log_layer']:.4f}"
        )

        torch.save(model.state_dict(), out_dir / "energy_model.pt")

    return history


@torch.no_grad()
def evaluate_shape_model(
    model: QReservoirLayerShapeModel,
    data: Dict,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, float]:
    n = min(args.eval_samples, data["incident_energies"].shape[0])
    incident = data["incident_energies"][:n]
    true_layers = data["layer_energies"][:n]
    true_shapes = [shape[:n] for shape in data["normalized_layer_shapes"]]
    noise = args.shape_noise_scale * torch.randn(n, len(model.layer_sizes), args.latent_dim, device=device)
    if args.shape_model == "coordinate":
        pred_shapes = model(incident, true_layers, noise, data["layer_coords"])
    else:
        pred_shapes = model(incident, true_layers, noise)
    losses = [
        shape_cross_entropy(true_shapes[layer_idx], pred_shapes[layer_idx])
        for layer_idx in range(len(model.layer_sizes))
    ]
    return {"shape_ce": float(torch.stack(losses).mean().cpu())}


def train_layer_shape_model(
    model: QReservoirLayerShapeModel,
    train: Dict,
    val: Dict,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> List[Dict[str, float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed + 17)
    n_layers = len(model.layer_sizes)
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        parts_epoch = []
        for idx in tqdm(
            batch_indices(train["incident_energies"].shape[0], args.batch_size, rng),
            desc=f"shape {epoch}/{args.epochs}",
            unit="batch",
        ):
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            incident = train["incident_energies"][idx_t]
            showers_true = train["showers"][idx_t]
            true_layers = train["layer_energies"][idx_t]
            true_shapes = [shape[idx_t] for shape in train["normalized_layer_shapes"]]
            noise = args.shape_noise_scale * torch.randn(len(idx), n_layers, args.latent_dim, device=device)

            if args.shape_model == "coordinate":
                pred_shapes = model(incident, true_layers, noise, train["layer_coords"])
            else:
                pred_shapes = model(incident, true_layers, noise)
            ce_loss = torch.stack(
                [
                    shape_cross_entropy(true_shapes[layer_idx], pred_shapes[layer_idx])
                    for layer_idx in range(n_layers)
                ]
            ).mean()
            showers_hat = reconstruct_showers(true_layers, pred_shapes)
            voxel_loss = F.mse_loss(torch.log1p(showers_hat), torch.log1p(showers_true))
            loss = ce_loss + args.lambda_voxel * voxel_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            parts_epoch.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "shape_ce": float(ce_loss.detach().cpu()),
                    "voxel": float(voxel_loss.detach().cpu()),
                }
            )

        mean_parts = {key: float(np.mean([p[key] for p in parts_epoch])) for key in parts_epoch[0]}
        mean_parts.update({"val_" + k: v for k, v in evaluate_shape_model(model, val, args, device).items()})
        mean_parts["epoch"] = epoch
        history.append(mean_parts)
        print(
            f"[shape epoch {epoch}] loss={mean_parts['loss']:.4f} "
            f"val_shape_ce={mean_parts['val_shape_ce']:.4f}"
        )

        torch.save(model.state_dict(), out_dir / "shape_model.pt")

    return history


@torch.no_grad()
def evaluate_generator(
    energy_model: QReservoirLayerEnergyModel,
    shape_model: QReservoirLayerShapeModel,
    data: Dict,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    n = min(args.eval_samples, data["showers"].shape[0])
    incident = data["incident_energies"][:n]
    showers_true = data["showers"][:n]
    layer_e_true = data["layer_energies"][:n]
    if args.shape_model == "coordinate":
        showers_hat, layer_e_hat, _ = sample_full_shower_coordinate(
            energy_model,
            shape_model,
            incident,
            args.latent_dim,
            data["layer_coords"],
            device,
            energy_noise_scale=args.energy_noise_scale,
            shape_noise_scale=args.shape_noise_scale,
            energy_sampling_sigma=args.energy_sampling_sigma,
            shape_temperature=args.shape_temperature,
        )
    else:
        showers_hat, layer_e_hat, _ = sample_full_shower(
            energy_model,
            shape_model,
            incident,
            args.latent_dim,
            device,
            energy_noise_scale=args.energy_noise_scale,
            shape_noise_scale=args.shape_noise_scale,
            energy_sampling_sigma=args.energy_sampling_sigma,
            shape_temperature=args.shape_temperature,
        )
    eps = 1e-8
    total_true = layer_e_true.sum(dim=1)
    total_hat = layer_e_hat.sum(dim=1)
    frac_true = layer_e_true / total_true.clamp_min(eps).unsqueeze(1)
    frac_hat = layer_e_hat / total_hat.clamp_min(eps).unsqueeze(1)
    metrics = {
        "mse_total": float(F.mse_loss(total_hat, total_true).cpu()),
        "log1p_mse_total": float(F.mse_loss(torch.log1p(total_hat), torch.log1p(total_true)).cpu()),
        "log1p_mse_layer": float(F.mse_loss(torch.log1p(layer_e_hat), torch.log1p(layer_e_true)).cpu()),
        "mae_layer_fractions": float(torch.mean(torch.abs(frac_hat - frac_true)).cpu()),
        "active_voxel_mae": float(
            torch.abs(
                active_voxel_counts_torch(showers_hat, args.active_threshold_rel, args.active_threshold_abs)
                - active_voxel_counts_torch(showers_true, args.active_threshold_rel, args.active_threshold_abs)
            ).mean().cpu()
        ),
    }
    return metrics, showers_hat.cpu().numpy(), layer_e_hat.cpu().numpy()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_event_limit(args)

    geometry = None
    if args.shape_model == "coordinate":
        geometry = CaloChallengeGeometry.from_xml(
            geometry_dir=args.geometry_dir,
            dataset=args.dataset,
            coordinate_mode=args.geometry_coordinates,
            geometry_xml=args.geometry_xml,
            particle=args.particle,
            layer_z_file=args.layer_z_file,
        )
        layer_sizes = list(geometry.layer_sizes)
        if args.dump_geometry:
            geometry.dump_geometry(out_dir / "geometry_dump")
    else:
        layer_sizes = parse_layer_sizes(args.layer_sizes)

    if args.demo or args.data_path is None:
        print("[data] using synthetic photon-like showers")
        data = make_toy_showers(args.max_samples, layer_sizes=layer_sizes, seed=args.seed)
        if geometry is not None:
            data.update(
                {
                    "layer_coords": [coords.astype(np.float32) for coords in geometry.layer_coords],
                    "geometry_metadata": dict(geometry.metadata),
                    "bin_edges": geometry.bin_edges.astype(np.int64),
                    "relevant_layers": geometry.relevant_layers.astype(np.int64),
                }
            )
    else:
        print(f"[data] loading {args.data_path}")
        data = load_showers(
            args.data_path,
            max_samples=args.max_samples,
            layer_sizes=layer_sizes,
            geometry=geometry,
            n_events=args.n_events,
        )

    n_events_loaded = data["showers"].shape[0]
    if n_events_loaded < MIN_EVENTS:
        raise ValueError(
            f"Only {n_events_loaded} events available, but the 70/15/15 split "
            f"needs at least {MIN_EVENTS} to give a non-empty validation and "
            f"test set. Increase --nEv."
        )

    train_np, val_np, test_np = split_generative_data(data, seed=args.seed)
    for name, subset in (("train", train_np), ("val", val_np), ("test", test_np)):
        if subset["showers"].shape[0] == 0:
            raise ValueError(
                f"The {name} split is empty with {n_events_loaded} events. "
                "Increase --nEv."
            )

    train = to_torch_data(train_np, device)
    val = to_torch_data(val_np, device)
    test = to_torch_data(test_np, device)
    actual_layer_sizes = data["layer_sizes"]
    n_layers = len(actual_layer_sizes)
    if actual_layer_sizes != layer_sizes:
        print(
            "[data] effective layer sizes differ from requested split: "
            f"requested={layer_sizes}, effective={actual_layer_sizes}"
        )
    print(
        f"[data] {n_events_loaded} events, {sum(actual_layer_sizes)} voxels, "
        f"{n_layers} layers {actual_layer_sizes}"
    )

    qml_device_name = backend_to_qml_device(args.backend)
    print("[model] building EncoderQReservoirDecoder energy and shape models")
    energy_model = QReservoirLayerEnergyModel(
        n_layers=n_layers,
        latent_dim=args.latent_dim,
        n_qubits=args.n_qubits,
        n_reservoir_layers=args.n_layers_reservoir,
        hidden_dim=args.hidden_dim,
        qml_device_name=qml_device_name,
        shots=args.n_shots,
        seed=args.seed,
        energy_scale=args.energy_scale,
        max_visible_fraction=args.max_visible_fraction,
        noise_mode=args.noise_mode,
    ).to(device)
    if args.shape_model == "coordinate":
        coord_dim = train["layer_coords"][0].shape[1]
        shape_model = QReservoirCoordinateShapeModel(
            layer_sizes=actual_layer_sizes,
            coord_dim=coord_dim,
            latent_dim=args.latent_dim,
            n_qubits=args.n_qubits,
            n_reservoir_layers=args.n_layers_reservoir,
            hidden_dim=args.hidden_dim,
            qml_device_name=qml_device_name,
            shots=args.n_shots,
            seed=args.seed + 100,
            energy_scale=args.energy_scale,
            noise_mode=args.noise_mode,
        ).to(device)
    else:
        shape_model = QReservoirLayerShapeModel(
            layer_sizes=actual_layer_sizes,
            latent_dim=args.latent_dim,
            n_qubits=args.n_qubits,
            n_reservoir_layers=args.n_layers_reservoir,
            hidden_dim=args.hidden_dim,
            qml_device_name=qml_device_name,
            shots=args.n_shots,
            seed=args.seed + 100,
            energy_scale=args.energy_scale,
            noise_mode=args.noise_mode,
        ).to(device)

    print("[model] quantum reservoir parameters are fixed buffers")
    print(f"  energy trainable reservoir params: {energy_model.block.trainable_quantum_parameter_count()}")
    print(f"  shape trainable reservoir params:  {shape_model.blocks[0].trainable_quantum_parameter_count()}")

    t0 = time.perf_counter()
    history = {}
    if args.stage in ("both", "energy"):
        history["energy"] = train_layer_energy_model(energy_model, train, val, args, device, out_dir)
    if args.stage in ("both", "shape"):
        history["shape"] = train_layer_shape_model(shape_model, train, val, args, device, out_dir)

    torch.save(
        {
            "energy_model": energy_model.state_dict(),
            "shape_model": shape_model.state_dict(),
            "args": vars(args),
            "layer_sizes": actual_layer_sizes,
        },
        out_dir / "checkpoint.pt",
    )

    metrics, generated_showers, generated_layer_e = evaluate_generator(
        energy_model, shape_model, test, args, device
    )
    print("[test metrics]")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6g}")

    incident_np = test["incident_energies"][: generated_showers.shape[0]].cpu().numpy()
    true_showers = test["showers"][: generated_showers.shape[0]].cpu().numpy()
    true_layer_e = test["layer_energies"][: generated_showers.shape[0]].cpu().numpy()
    save_hdf5(out_dir / "generated_showers.hdf5", incident_np, generated_showers, generated_layer_e)
    plot_validation(
        out_dir,
        incident_np,
        true_showers,
        generated_showers,
        true_layer_e,
        generated_layer_e,
        actual_layer_sizes,
        active_threshold_rel=args.active_threshold_rel,
        active_threshold_abs=args.active_threshold_abs,
    )

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"history": history, "test": metrics, "seconds": time.perf_counter() - t0}, f, indent=2)

    print(f"[done] outputs saved in {out_dir}")


if __name__ == "__main__":
    main()
