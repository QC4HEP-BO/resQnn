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

        conditioning + noise -> classical encoder -> angles
        angles -> fixed PennyLane quantum reservoir -> <Z_i>
        <Z_i> -> classical decoder -> output

    Only encoder and decoder parameters are trainable. The random reservoir
    angles are fixed buffers, so optimizers will not update them.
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
    ) -> None:
        super().__init__()
        if n_qubits > 20:
            raise ValueError("Keep n_qubits <= 20 for hardware-aware studies.")
        if n_reservoir_layers > 15:
            raise ValueError("Keep n_reservoir_layers <= 15 for shallow NISQ circuits.")

        self.condition_dim = condition_dim
        self.output_dim = output_dim
        self.n_qubits = n_qubits
        self.n_reservoir_layers = n_reservoir_layers
        self.output_activation = output_activation

        self.encoder = _mlp(condition_dim, encoder_hidden_dim, n_qubits)
        self.decoder = _mlp(n_qubits, decoder_hidden_dim, output_dim)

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

    def forward(
        self,
        condition: torch.Tensor,
        return_features: bool = False,
    ):
        angles = self.encode_angles(condition)
        features = self.reservoir_features(angles)
        raw = self.decoder(features)
        output = self._activate(raw)
        if return_features:
            return output, features, angles
        return output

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
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.latent_dim = latent_dim
        self.energy_scale = energy_scale
        self.max_visible_fraction = max_visible_fraction
        self.block = EncoderQReservoirDecoder(
            condition_dim=1 + latent_dim,
            output_dim=1 + n_layers,
            n_qubits=n_qubits,
            n_reservoir_layers=n_reservoir_layers,
            encoder_hidden_dim=hidden_dim,
            decoder_hidden_dim=hidden_dim,
            qml_device_name=qml_device_name,
            shots=shots,
            output_activation="identity",
            seed=seed,
        )

    def make_condition(self, incident_energy: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        log_e = torch.log1p(incident_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        return torch.cat([log_e, noise], dim=1)

    def forward(
        self,
        incident_energy: torch.Tensor,
        noise: torch.Tensor,
        return_parts: bool = False,
    ):
        raw = self.block(self.make_condition(incident_energy, noise))
        visible_fraction = self.max_visible_fraction * torch.sigmoid(raw[:, :1])
        layer_fractions = torch.softmax(raw[:, 1:], dim=1)
        total_visible = incident_energy.unsqueeze(1) * visible_fraction
        layer_energies = total_visible * layer_fractions
        if return_parts:
            return layer_energies, total_visible, layer_fractions
        return layer_energies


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
    ) -> None:
        super().__init__()
        self.layer_sizes = layer_sizes
        self.latent_dim = latent_dim
        self.energy_scale = energy_scale
        condition_dim = 3 + latent_dim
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
        n_samples = incident_energy.shape[0]
        log_inc = torch.log1p(incident_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        log_layer = torch.log1p(layer_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        layer_code = torch.full(
            (n_samples, 1),
            float(layer_idx) / max(len(self.layer_sizes) - 1, 1),
            device=incident_energy.device,
            dtype=incident_energy.dtype,
        )
        return torch.cat([log_inc, log_layer, layer_code, noise], dim=1)

    def forward_layer(
        self,
        layer_idx: int,
        incident_energy: torch.Tensor,
        layer_energy: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.make_condition(incident_energy, layer_energy, layer_idx, noise)
        return self.blocks[layer_idx](condition)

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
    ) -> None:
        super().__init__()
        self.layer_sizes = layer_sizes
        self.coord_dim = coord_dim
        self.latent_dim = latent_dim
        self.energy_scale = energy_scale
        condition_dim = 3 + latent_dim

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
        n_samples = incident_energy.shape[0]
        log_inc = torch.log1p(incident_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        log_layer = torch.log1p(layer_energy.clamp_min(0.0)).unsqueeze(1) / self.energy_scale
        layer_code = torch.full(
            (n_samples, 1),
            float(layer_idx) / max(len(self.layer_sizes) - 1, 1),
            device=incident_energy.device,
            dtype=incident_energy.dtype,
        )
        return torch.cat([log_inc, log_layer, layer_code, noise], dim=1)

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
        event_features = self.blocks[layer_idx](condition)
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


def layer_energy_loss(
    layer_energies_true: torch.Tensor,
    layer_energies_hat: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, dict]:
    """Stable energy loss on log1p energies plus layer-fraction agreement."""
    total_true = layer_energies_true.sum(dim=1, keepdim=True)
    total_hat = layer_energies_hat.sum(dim=1, keepdim=True)
    frac_true = layer_energies_true / total_true.clamp_min(eps)
    frac_hat = layer_energies_hat / total_hat.clamp_min(eps)
    log_layer = F.smooth_l1_loss(torch.log1p(layer_energies_hat), torch.log1p(layer_energies_true))
    log_total = F.smooth_l1_loss(torch.log1p(total_hat), torch.log1p(total_true))
    frac_loss = F.mse_loss(frac_hat, frac_true)
    loss = log_layer + log_total + 0.2 * frac_loss
    parts = {
        "loss": float(loss.detach().cpu()),
        "log_layer": float(log_layer.detach().cpu()),
        "log_total": float(log_total.detach().cpu()),
        "fraction": float(frac_loss.detach().cpu()),
    }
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
