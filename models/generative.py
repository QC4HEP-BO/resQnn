"""
Reusable PyTorch/PennyLane modules for generative calorimeter simulation.

The central block is EncoderQReservoirDecoder:
  trainable classical encoder -> fixed random quantum reservoir -> trainable decoder

The reservoir parameters are registered as buffers, not nn.Parameters. This
keeps the quantum circuit fixed while allowing gradients through the classical
encoder and decoder in simulation.
"""

from typing import List, Tuple

import numpy as np
import pennylane as qml
import torch
from torch import nn
import torch.nn.functional as F


NOISE_MODES = ("pre", "post")


def _validate_noise_mode(noise_mode: str) -> None:
    if noise_mode not in NOISE_MODES:
        raise ValueError(
            f"noise_mode must be one of {NOISE_MODES}, got {noise_mode!r}."
        )


def _as_event_vector(energy: torch.Tensor) -> torch.Tensor:
    """Accept (N,) or (N, 1) energies and always return (N,).

    Without this, an (N, 1) input silently broadcasts to (N, N, ...) further
    down instead of failing, or produces a confusing dimension error.
    """
    if energy.dim() == 2 and energy.shape[1] == 1:
        return energy.squeeze(1)
    if energy.dim() != 1:
        raise ValueError(
            f"Expected incident/layer energy of shape (N,) or (N, 1), got "
            f"{tuple(energy.shape)}."
        )
    return energy


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class EncoderQReservoirDecoder(nn.Module):
    """
    Reusable hybrid block:

        conditioning [+ noise] -> classical encoder -> angles
        angles -> fixed PennyLane quantum reservoir -> <Z_i>
        <Z_i> [+ noise] -> classical decoder -> output

    Only encoder and decoder parameters are trainable. The random reservoir
    angles are fixed buffers, so optimizers will not update them.

    `noise_dim` selects where the latent noise enters:

        noise_dim = 0   noise is expected to be part of `condition`, so it
                        travels through the quantum circuit. Every ensemble
                        member then costs a full quantum forward pass.
        noise_dim > 0   noise is concatenated to the reservoir features
                        instead. The reservoir sees only the physics
                        conditioning, so `decode_many` evaluates the circuit
                        once and reuses it for the whole ensemble.
    """

    def __init__(
        self,
        condition_dim: int,
        output_dim: int,
        n_qubits: int = 8,
        n_reservoir_layers: int = 2,
        encoder_hidden_dim: int = 64,
        decoder_hidden_dim: int = 64,
        qml_device_name: str = "default.qubit",
        shots: int = None,
        output_activation: str = "identity",
        seed: int = 42,
        noise_dim: int = 0,
    ) -> None:
        super().__init__()
        if n_qubits > 20:
            raise ValueError("Keep n_qubits <= 20 for hardware-aware studies.")
        if n_reservoir_layers > 15:
            raise ValueError("Keep n_reservoir_layers <= 15 for shallow NISQ circuits.")
        if noise_dim < 0:
            raise ValueError(f"noise_dim must be >= 0, got {noise_dim}.")

        self.condition_dim = condition_dim
        self.output_dim = output_dim
        self.n_qubits = n_qubits
        self.n_reservoir_layers = n_reservoir_layers
        self.output_activation = output_activation
        self.noise_dim = noise_dim

        self.encoder = _mlp(condition_dim, encoder_hidden_dim, n_qubits)
        self.decoder = _mlp(n_qubits + noise_dim, decoder_hidden_dim, output_dim)

        rng = np.random.default_rng(seed)
        params = rng.uniform(
            low=0.0,
            high=2.0 * np.pi,
            size=(n_reservoir_layers, n_qubits, 3),
        ).astype(np.float32)
        self.register_buffer("reservoir_params", torch.tensor(params))

        self.q_device = qml.device(qml_device_name, wires=n_qubits, shots=shots)
        diff_method = "backprop" if shots is None and qml_device_name == "default.qubit" else "parameter-shift"

        @qml.qnode(self.q_device, interface="torch", diff_method=diff_method)
        def circuit(angles):
            qml.AngleEmbedding(angles, wires=range(n_qubits), rotation="X")

            for layer in range(n_reservoir_layers):
                for wire in range(n_qubits):
                    qml.RX(self.reservoir_params[layer, wire, 0], wires=wire)
                    qml.RZ(self.reservoir_params[layer, wire, 1], wires=wire)
                    qml.RX(self.reservoir_params[layer, wire, 2], wires=wire)

                for wire in range(n_qubits):
                    qml.CZ(wires=[wire, (wire + 1) % n_qubits])

            return [qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits)]

        self._circuit = circuit

    def encode_angles(self, condition: torch.Tensor) -> torch.Tensor:
        """Map conditioning variables to rotation angles in [0, pi]."""
        return torch.pi * torch.sigmoid(self.encoder(condition))

    def reservoir_features(self, angles: torch.Tensor) -> torch.Tensor:
        """Evaluate the fixed reservoir for a batch of angle vectors."""
        features = []
        for sample_angles in angles:
            out = self._circuit(sample_angles)
            if isinstance(out, torch.Tensor):
                feature = out
            else:
                feature = torch.stack(list(out))
            features.append(feature.to(device=angles.device, dtype=angles.dtype))
        return torch.stack(features, dim=0)

    def _activate(self, raw: torch.Tensor) -> torch.Tensor:
        if self.output_activation == "identity":
            return raw
        if self.output_activation == "softmax":
            return torch.softmax(raw, dim=1)
        if self.output_activation == "positive":
            return F.softplus(raw)
        raise ValueError(f"Unknown output_activation: {self.output_activation}")

    def _decode(self, features: torch.Tensor, noise) -> torch.Tensor:
        if self.noise_dim > 0:
            if noise is None:
                raise ValueError(
                    f"This block was built with noise_dim={self.noise_dim}, so "
                    "forward() requires a noise tensor."
                )
            if noise.dim() != 2 or noise.shape[1] != self.noise_dim:
                raise ValueError(
                    f"noise must have shape (batch, {self.noise_dim}), got "
                    f"{tuple(noise.shape)}."
                )
            features = torch.cat([features, noise], dim=1)
        elif noise is not None:
            raise ValueError(
                "This block was built with noise_dim=0, so the noise belongs in "
                "`condition`, not in the `noise` argument."
            )
        return self._activate(self.decoder(features))

    def forward(
        self,
        condition: torch.Tensor,
        noise=None,
        return_features: bool = False,
    ):
        angles = self.encode_angles(condition)
        features = self.reservoir_features(angles)
        output = self._decode(features, noise)
        if return_features:
            return output, features, angles
        return output

    def decode_many(self, condition: torch.Tensor, noises: torch.Tensor) -> torch.Tensor:
        """Decode one conditioning into M outputs, sharing the quantum pass.

        Args:
            condition: (batch, condition_dim)
            noises:    (batch, M, noise_dim)
        Returns:
            (batch, M, output_dim)

        Only valid when noise_dim > 0. The reservoir is evaluated once, so an
        M-member ensemble costs the same quantum time as a single sample.
        """
        if self.noise_dim == 0:
            raise ValueError(
                "decode_many needs noise_dim > 0. With noise_dim=0 the noise "
                "goes through the circuit, so each member needs its own pass."
            )
        if noises.dim() != 3 or noises.shape[2] != self.noise_dim:
            raise ValueError(
                f"noises must have shape (batch, M, {self.noise_dim}), got "
                f"{tuple(noises.shape)}."
            )
        features = self.reservoir_features(self.encode_angles(condition))
        return torch.stack(
            [self._decode(features, noises[:, i]) for i in range(noises.shape[1])],
            dim=1,
        )

    def trainable_quantum_parameter_count(self) -> int:
        """Return the number of trainable parameters belonging to the reservoir."""
        return 0


class QReservoirLayerEnergyModel(nn.Module):
    """
    Generate positive layer energies with the hybrid block.

    Input: incident energy and latent noise.
    Output: E_layers = E_inc * visible_fraction * softmax(layer_logits).
    """

    def __init__(
        self,
        n_layers: int,
        latent_dim: int = 4,
        n_qubits: int = 8,
        n_reservoir_layers: int = 2,
        hidden_dim: int = 64,
        qml_device_name: str = "default.qubit",
        shots: int = None,
        seed: int = 42,
        energy_scale: float = 12.0,
        max_visible_fraction: float = 1.2,
        noise_mode: str = "pre",
    ) -> None:
        super().__init__()
        _validate_noise_mode(noise_mode)
        self.n_layers = n_layers
        self.latent_dim = latent_dim
        self.energy_scale = energy_scale
        self.max_visible_fraction = max_visible_fraction
        self.noise_mode = noise_mode
        pre = noise_mode == "pre"
        self.block = EncoderQReservoirDecoder(
            condition_dim=1 + (latent_dim if pre else 0),
            output_dim=1 + n_layers,
            n_qubits=n_qubits,
            n_reservoir_layers=n_reservoir_layers,
            encoder_hidden_dim=hidden_dim,
            decoder_hidden_dim=hidden_dim,
            qml_device_name=qml_device_name,
            shots=shots,
            output_activation="identity",
            seed=seed,
            noise_dim=0 if pre else latent_dim,
        )

    def make_condition(self, incident_energy: torch.Tensor, noise=None) -> torch.Tensor:
        # buil encoder input
        incident_energy = _as_event_vector(incident_energy)
        log_e = torch.log1p(incident_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        if self.noise_mode == "pre":
            if noise is None:
                raise ValueError("noise_mode='pre' requires the latent noise.")
            return torch.cat([log_e, noise], dim=1)
        return log_e

    def _assemble(self, incident_energy: torch.Tensor, raw: torch.Tensor):
        """Turn raw decoder outputs into layer energies.

        Works for raw of shape (B, 1 + L) and (B, M, 1 + L) alike.
        """
        visible_fraction = self.max_visible_fraction * torch.sigmoid(raw[..., :1])
        layer_fractions = torch.softmax(raw[..., 1:], dim=-1)
        incident = incident_energy.view(-1, *([1] * (raw.dim() - 1)))
        total_visible = incident * visible_fraction
        return total_visible * layer_fractions, total_visible, layer_fractions

    def forward(
        self,
        incident_energy: torch.Tensor,
        noise: torch.Tensor,
        return_parts: bool = False,
    ):
        incident_energy = _as_event_vector(incident_energy)
        if self.noise_mode == "pre":
            raw = self.block(self.make_condition(incident_energy, noise))
        else:
            raw = self.block(self.make_condition(incident_energy), noise=noise)
        layer_energies, total_visible, layer_fractions = self._assemble(incident_energy, raw)
        if return_parts:
            return layer_energies, total_visible, layer_fractions
        return layer_energies

    def forward_many(self, incident_energy: torch.Tensor, noises: torch.Tensor) -> torch.Tensor:
        """Generate M layer-energy vectors per event.

        Args:
            incident_energy: (B,) or (B, 1)
            noises:          (B, M, latent_dim)
        Returns:
            (B, M, n_layers)

        With noise_mode='post' the quantum reservoir is evaluated once for the
        whole ensemble, so M samples cost one quantum forward pass instead of M.
        """
        incident_energy = _as_event_vector(incident_energy)
        if noises.dim() != 3 or noises.shape[2] != self.latent_dim:
            raise ValueError(
                f"noises must have shape (batch, M, {self.latent_dim}), got "
                f"{tuple(noises.shape)}."
            )
        if self.noise_mode == "post":
            raw = self.block.decode_many(self.make_condition(incident_energy), noises)
            return self._assemble(incident_energy, raw)[0]
        return torch.stack(
            [self.forward(incident_energy, noises[:, i]) for i in range(noises.shape[1])],
            dim=1,
        )


class QReservoirLayerShapeModel(nn.Module):
    """
    Generate one normalized shower shape per calorimeter layer.

    Input for layer l: log1p(E_inc), log1p(E_layer_l), layer_id, latent noise.
    Output: positive shape with sum_i shape_i = 1.
    """

    def __init__(
        self,
        layer_sizes: List[int],
        latent_dim: int = 4,
        n_qubits: int = 8,
        n_reservoir_layers: int = 2,
        hidden_dim: int = 64,
        qml_device_name: str = "default.qubit",
        shots: int = None,
        seed: int = 123,
        energy_scale: float = 12.0,
        noise_mode: str = "pre",
    ) -> None:
        super().__init__()
        _validate_noise_mode(noise_mode)
        self.layer_sizes = layer_sizes
        self.latent_dim = latent_dim
        self.energy_scale = energy_scale
        self.noise_mode = noise_mode
        pre = noise_mode == "pre"
        condition_dim = 3 + (latent_dim if pre else 0)
        self.blocks = nn.ModuleList(
            [
                EncoderQReservoirDecoder(
                    condition_dim=condition_dim,
                    output_dim=layer_size,
                    n_qubits=n_qubits,
                    n_reservoir_layers=n_reservoir_layers,
                    encoder_hidden_dim=hidden_dim,
                    decoder_hidden_dim=hidden_dim,
                    qml_device_name=qml_device_name,
                    shots=shots,
                    output_activation="softmax",
                    seed=seed + layer_idx,
                    noise_dim=0 if pre else latent_dim,
                )
                for layer_idx, layer_size in enumerate(layer_sizes)
            ]
        )

    def make_condition(
        self,
        incident_energy: torch.Tensor,
        layer_energy: torch.Tensor,
        layer_idx: int,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        incident_energy = _as_event_vector(incident_energy)
        layer_energy = _as_event_vector(layer_energy)
        n_samples = incident_energy.shape[0]
        log_inc = torch.log1p(incident_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        log_layer = torch.log1p(layer_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        layer_code = torch.full(
            (n_samples, 1),
            float(layer_idx) / max(len(self.layer_sizes) - 1, 1),
            device=incident_energy.device,
            dtype=incident_energy.dtype,
        )
        parts = [log_inc, log_layer, layer_code]
        if self.noise_mode == "pre":
            if noise is None:
                raise ValueError("noise_mode='pre' requires the latent noise.")
            parts.append(noise)
        return torch.cat(parts, dim=1)

    def forward_layer(
        self,
        layer_idx: int,
        incident_energy: torch.Tensor,
        layer_energy: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.make_condition(incident_energy, layer_energy, layer_idx, noise)
        if self.noise_mode == "pre":
            return self.blocks[layer_idx](condition)
        return self.blocks[layer_idx](condition, noise=noise)

    def forward(
        self,
        incident_energy: torch.Tensor,
        layer_energies: torch.Tensor,
        noises: torch.Tensor,
    ) -> List[torch.Tensor]:
        return [
            self.forward_layer(layer_idx, incident_energy, layer_energies[:, layer_idx], noises[:, layer_idx, :])
            for layer_idx in range(len(self.layer_sizes))
        ]


class QReservoirCoordinateShapeModel(nn.Module):
    """
    Coordinate-aware shape model.

    For each layer, a hybrid EncoderQReservoirDecoder maps event-level
    conditioning to quantum reservoir features. A shared voxel decoder then
    scores each voxel from [event_features, voxel_coordinates], and a softmax
    over voxels gives a normalized layer shape.
    """

    def __init__(
        self,
        layer_sizes: List[int],
        coord_dim: int,
        latent_dim: int = 4,
        n_qubits: int = 8,
        n_reservoir_layers: int = 2,
        hidden_dim: int = 64,
        coord_hidden_dim: int = 64,
        qml_device_name: str = "default.qubit",
        shots: int = None,
        seed: int = 321,
        energy_scale: float = 12.0,
        noise_mode: str = "pre",
    ) -> None:
        super().__init__()
        _validate_noise_mode(noise_mode)
        self.layer_sizes = layer_sizes
        self.coord_dim = coord_dim
        self.latent_dim = latent_dim
        self.energy_scale = energy_scale
        self.noise_mode = noise_mode
        pre = noise_mode == "pre"
        condition_dim = 3 + (latent_dim if pre else 0)

        self.blocks = nn.ModuleList(
            [
                EncoderQReservoirDecoder(
                    condition_dim=condition_dim,
                    output_dim=n_qubits,
                    n_qubits=n_qubits,
                    n_reservoir_layers=n_reservoir_layers,
                    encoder_hidden_dim=hidden_dim,
                    decoder_hidden_dim=hidden_dim,
                    qml_device_name=qml_device_name,
                    shots=shots,
                    output_activation="identity",
                    seed=seed + layer_idx,
                    noise_dim=0 if pre else latent_dim,
                )
                for layer_idx, _ in enumerate(layer_sizes)
            ]
        )
        self.coordinate_decoder = nn.Sequential(
            nn.Linear(n_qubits + coord_dim, coord_hidden_dim),
            nn.SiLU(),
            nn.Linear(coord_hidden_dim, coord_hidden_dim),
            nn.SiLU(),
            nn.Linear(coord_hidden_dim, 1),
        )

    def make_condition(
        self,
        incident_energy: torch.Tensor,
        layer_energy: torch.Tensor,
        layer_idx: int,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        incident_energy = _as_event_vector(incident_energy)
        layer_energy = _as_event_vector(layer_energy)
        n_samples = incident_energy.shape[0]
        log_inc = torch.log1p(incident_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        log_layer = torch.log1p(layer_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        layer_code = torch.full(
            (n_samples, 1),
            float(layer_idx) / max(len(self.layer_sizes) - 1, 1),
            device=incident_energy.device,
            dtype=incident_energy.dtype,
        )
        parts = [log_inc, log_layer, layer_code]
        if self.noise_mode == "pre":
            if noise is None:
                raise ValueError("noise_mode='pre' requires the latent noise.")
            parts.append(noise)
        return torch.cat(parts, dim=1)

    def forward_layer(
        self,
        layer_idx: int,
        incident_energy: torch.Tensor,
        layer_energy: torch.Tensor,
        noise: torch.Tensor,
        layer_coords: torch.Tensor,
    ) -> torch.Tensor:
        if layer_coords.shape != (self.layer_sizes[layer_idx], self.coord_dim):
            raise ValueError(
                f"layer_coords for layer {layer_idx} has shape {tuple(layer_coords.shape)}, "
                f"expected {(self.layer_sizes[layer_idx], self.coord_dim)}."
            )

        condition = self.make_condition(incident_energy, layer_energy, layer_idx, noise)
        if self.noise_mode == "pre":
            event_features = self.blocks[layer_idx](condition)
        else:
            event_features = self.blocks[layer_idx](condition, noise=noise)
        n_samples = incident_energy.shape[0]
        n_voxels = layer_coords.shape[0]
        coords = layer_coords.to(device=incident_energy.device, dtype=incident_energy.dtype)
        event_features = event_features[:, None, :].expand(n_samples, n_voxels, event_features.shape[1])
        coords = coords[None, :, :].expand(n_samples, n_voxels, self.coord_dim)
        decoder_input = torch.cat([event_features, coords], dim=2)
        scores = self.coordinate_decoder(decoder_input).squeeze(-1)
        return torch.softmax(scores, dim=1)

    def forward(
        self,
        incident_energy: torch.Tensor,
        layer_energies: torch.Tensor,
        noises: torch.Tensor,
        layer_coords: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        return [
            self.forward_layer(
                layer_idx,
                incident_energy,
                layer_energies[:, layer_idx],
                noises[:, layer_idx, :],
                layer_coords[layer_idx],
            )
            for layer_idx in range(len(self.layer_sizes))
        ]


def reconstruct_showers(layer_energies: torch.Tensor, shapes: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate E_l * normalized_shape_l into one flat shower tensor."""
    layers = [layer_energies[:, i : i + 1] * shape for i, shape in enumerate(shapes)]
    return torch.cat(layers, dim=1)


def shape_cross_entropy(shape_true: torch.Tensor, shape_hat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Cross entropy for normalized positive calorimeter layer shapes."""
    return -(shape_true * torch.log(shape_hat.clamp_min(eps))).sum(dim=1).mean()


def _safe_norm(diff: torch.Tensor, dim: int, eps: float = 1e-12) -> torch.Tensor:
    # Euclidean norm whose gradient stays finite at zero.
    
    return torch.sqrt((diff ** 2).sum(dim=dim) + eps)


def energy_score_loss(
    samples: torch.Tensor,
    target: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """Energy score:

        ES = E||X - y||^beta - 0.5 * E||X - X'||^beta,   X, X' ~ P iid

    Strictly proper for beta in (0, 2)
    Args:
        samples: (B, M, D) with M >= 2 generated samples per event.
        target:  (B, D) observed value.
    """
    if not 0.0 < beta < 2.0:
        raise ValueError(f"beta must be in (0, 2) for a proper score, got {beta}.")
    if samples.dim() != 3:
        raise ValueError(f"samples must be (B, M, D), got {tuple(samples.shape)}.")
    if target.dim() != 2:
        raise ValueError(f"target must be (B, D), got {tuple(target.shape)}.")
    n_samples = samples.shape[1]
    if n_samples < 2:
        raise ValueError(
            "The energy score needs at least 2 samples per event; with 1 it "
            "degenerates into a plain regression loss."
        )

    term_obs = _safe_norm(samples - target.unsqueeze(1), dim=2) ** beta
    pairwise = _safe_norm(samples.unsqueeze(2) - samples.unsqueeze(1), dim=3) ** beta

    # The i == j diagonal contributes zero and is excluded from the pair count,
    # which keeps the estimator unbiased.
    score = term_obs.mean(dim=1) - pairwise.sum(dim=(1, 2)) / (
        2.0 * n_samples * (n_samples - 1)
    )
    return score.mean()


def layer_energy_loss(
    layer_energies_true: torch.Tensor,
    layer_energies_hat: torch.Tensor,
    eps: float = 1e-8,
    lambda_fraction: float = 0.2,
    lambda_variance: float = 0.0,
) -> Tuple[torch.Tensor, dict]:
    """Stable energy loss on log1p energies plus layer-fraction agreement.

        loss = log_layer + log_total
             + lambda_fraction * frac_loss
             + lambda_variance * relu(var_true - var_hat)

    The defaults reproduce the original loss exactly, so `--loss regression`
    is unchanged; `--loss regression-with-lambda` exposes the two weights.

    """
    total_true = layer_energies_true.sum(dim=1, keepdim=True)
    total_hat = layer_energies_hat.sum(dim=1, keepdim=True)
    frac_true = layer_energies_true / total_true.clamp_min(eps)
    frac_hat = layer_energies_hat / total_hat.clamp_min(eps)
    log_layer = F.smooth_l1_loss(torch.log1p(layer_energies_hat), torch.log1p(layer_energies_true))
    log_total = F.smooth_l1_loss(torch.log1p(total_hat), torch.log1p(total_true))
    frac_loss = F.mse_loss(frac_hat, frac_true)

    loss = log_layer + log_total + lambda_fraction * frac_loss
    parts = {
        "loss": 0.0,
        "log_layer": float(log_layer.detach().cpu()),
        "log_total": float(log_total.detach().cpu()),
        "fraction": float(frac_loss.detach().cpu()),
    }

    if lambda_variance != 0.0:
        var_hat = torch.log1p(layer_energies_hat).flatten().var()
        var_true = torch.log1p(layer_energies_true).flatten().var()
        variance_loss = F.relu(var_true - var_hat)
        loss = loss + lambda_variance * variance_loss
        parts["variance"] = float(variance_loss.detach().cpu())
        parts["var_hat"] = float(var_hat.detach().cpu())
        parts["var_true"] = float(var_true.detach().cpu())

    parts["loss"] = float(loss.detach().cpu())
    return loss, parts


def sample_full_shower(
    energy_model: QReservoirLayerEnergyModel,
    shape_model: QReservoirLayerShapeModel,
    incident_energy: torch.Tensor,
    latent_dim: int,
    device: torch.device,
    energy_noise_scale: float = 1.0,
    shape_noise_scale: float = 1.0,
    energy_sampling_sigma: float = 0.0,
    shape_temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """Generate complete showers for a batch of incident energies."""
    z_energy = energy_noise_scale * torch.randn(incident_energy.shape[0], latent_dim, device=device)
    layer_energies = energy_model(incident_energy, z_energy)
    if energy_sampling_sigma > 0.0:
        layer_energies = layer_energies * torch.exp(
            energy_sampling_sigma * torch.randn_like(layer_energies)
        )
    z_shape = shape_noise_scale * torch.randn(incident_energy.shape[0], len(shape_model.layer_sizes), latent_dim, device=device)
    shapes = shape_model(incident_energy, layer_energies, z_shape)
    shapes = apply_shape_temperature(shapes, shape_temperature)
    showers = reconstruct_showers(layer_energies, shapes)
    return showers, layer_energies, shapes


def apply_shape_temperature(shapes: List[torch.Tensor], temperature: float) -> List[torch.Tensor]:
    """Rescale normalized shape probabilities at sampling time."""
    if abs(temperature - 1.0) < 1e-8:
        return shapes
    if temperature <= 0.0:
        raise ValueError("shape_temperature must be positive.")
    result = []
    for shape in shapes:
        scaled = shape.clamp_min(1e-12).pow(1.0 / temperature)
        result.append(scaled / scaled.sum(dim=1, keepdim=True).clamp_min(1e-12))
    return result


def sample_full_shower_coordinate(
    energy_model: QReservoirLayerEnergyModel,
    shape_model: QReservoirCoordinateShapeModel,
    incident_energy: torch.Tensor,
    latent_dim: int,
    layer_coords: List[torch.Tensor],
    device: torch.device,
    energy_noise_scale: float = 1.0,
    shape_noise_scale: float = 1.0,
    energy_sampling_sigma: float = 0.0,
    shape_temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """Generate complete showers with the coordinate-aware shape model."""
    z_energy = energy_noise_scale * torch.randn(incident_energy.shape[0], latent_dim, device=device)
    layer_energies = energy_model(incident_energy, z_energy)
    if energy_sampling_sigma > 0.0:
        layer_energies = layer_energies * torch.exp(
            energy_sampling_sigma * torch.randn_like(layer_energies)
        )
    z_shape = shape_noise_scale * torch.randn(incident_energy.shape[0], len(shape_model.layer_sizes), latent_dim, device=device)
    shapes = shape_model(incident_energy, layer_energies, z_shape, layer_coords)
    shapes = apply_shape_temperature(shapes, shape_temperature)
    showers = reconstruct_showers(layer_energies, shapes)
    return showers, layer_energies, shapes
