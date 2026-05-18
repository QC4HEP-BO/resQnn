"""
circuits/reservoir.py

Quantum Reservoir circuit implemented with PennyLane.

Design:
  1. Angle embedding  — encodes input features as RX/RY rotations on each qubit.
  2. Reservoir unitary — fixed random parametric layers with entangling CZ gates.
     Parameters are drawn once at construction and FROZEN (never trained).
  3. Measurement      — expectation values ⟨Z_i⟩ for all qubits → readout vector.

Hardware constraints observed:
  - Only native-friendly gates: RX, RZ, CZ (= CNOT up to single-qubit rotations)
  - Total depth ≤ 15 layers (configurable)
  - ≤ 20 qubits
"""

import numpy as np
import pennylane as qml
from typing import Callable, Optional


# ------------------------------------------------------------------
# Reservoir construction
# ------------------------------------------------------------------

class QuantumReservoir:
    """
    Fixed random quantum reservoir for feature extraction.

    Args:
        n_qubits:   Number of qubits (≤ 20 for hardware compatibility).
        n_layers:   Number of reservoir layers (≤ 15 recommended).
        seed:       Random seed for reproducible reservoir parameters.
        backend:    'simulation', 'lightning', or 'ibmq'.
        ibmq_backend: IBM Quantum backend name (used when backend='ibmq').
        n_shots:    Number of measurement shots (None = analytic for simulation).
        ibmq_token: IBM Quantum API token (reads env var IBM_QUANTUM_TOKEN if None).
    """

    def __init__(
        self,
        n_qubits: int = 16,
        n_layers: int = 8,
        seed: int = 42,
        backend: str = "simulation",
        ibmq_backend: str = "ibm_nairobi",
        n_shots: Optional[int] = None,
        ibmq_token: Optional[str] = None,
    ) -> None:
        assert n_qubits <= 20, "Keep n_qubits ≤ 20 for hardware feasibility."
        assert n_layers <= 15, "Keep n_layers ≤ 15 to limit circuit depth."

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.seed = seed

        # --- draw reservoir parameters once and freeze ---
        rng = np.random.default_rng(seed)
        # Each layer: 3 angles per qubit (RX, RZ, RX sandwich)
        self._params = rng.uniform(0, 2 * np.pi, (n_layers, n_qubits, 3)).astype(
            np.float32
        )

        # --- build PennyLane device ---
        self.device = self._build_device(
            backend, n_qubits, n_shots, ibmq_backend, ibmq_token
        )

        # --- compile QNode ---
        self._qnode = self._build_qnode()

    # ------------------------------------------------------------------
    # Device factory
    # ------------------------------------------------------------------

    def _build_device(
        self,
        backend: str,
        n_qubits: int,
        n_shots: Optional[int],
        ibmq_backend: str,
        ibmq_token: Optional[str],
    ) -> qml.Device:
        shots_kw = {"shots": n_shots} if n_shots is not None else {}

        if backend == "simulation":
            # Pure-state simulator — fast, analytic or shot-based
            return qml.device("default.qubit", wires=n_qubits, **shots_kw)

        elif backend == "lightning":
            # C++ accelerated simulator (drop-in replacement, faster for >16 qubits)
            return qml.device("lightning.qubit", wires=n_qubits, **shots_kw)

        elif backend == "ibmq":
            # HARDWARE NOTE: requires pennylane-qiskit and a valid IBM token.
            # Install: pip install pennylane-qiskit qiskit-ibm-runtime
            import os

            token = ibmq_token or os.environ.get("IBM_QUANTUM_TOKEN")
            if not token:
                raise ValueError(
                    "IBM Quantum token required. Set IBM_QUANTUM_TOKEN env var "
                    "or pass --ibmq-token."
                )
            # HARDWARE NOTE: shots must be set for real hardware
            if n_shots is None:
                n_shots = 1024
            return qml.device(
                "qiskit.ibmq",
                wires=n_qubits,
                backend=ibmq_backend,
                ibmqx_token=token,
                shots=n_shots,
            )

        else:
            raise ValueError(f"Unknown backend '{backend}'. Choose: simulation, lightning, ibmq")

    # ------------------------------------------------------------------
    # Circuit definition
    # ------------------------------------------------------------------

    def _build_qnode(self) -> Callable:
        dev = self.device
        n_qubits = self.n_qubits
        n_layers = self.n_layers
        params = self._params  # frozen reservoir parameters

        @qml.qnode(dev, interface="numpy")
        def circuit(x: np.ndarray) -> list:
            """
            Args:
                x: (n_qubits,) feature vector, values in [0, π].

            Returns:
                List of n_qubits expectation values ⟨Z_i⟩.
            """
            # --- 1. Angle embedding ---
            # RX(x_i) on each qubit encodes the input features.
            # HARDWARE NOTE: AngleEmbedding uses RX by default; RY is equally valid.
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation="X")

            # --- 2. Reservoir layers ---
            for layer in range(n_layers):
                # Single-qubit rotation block: RX-RZ-RX decomposition
                # (approximates any SU(2) with 3 parameters, hardware-native)
                for q in range(n_qubits):
                    qml.RX(params[layer, q, 0], wires=q)
                    qml.RZ(params[layer, q, 1], wires=q)
                    qml.RX(params[layer, q, 2], wires=q)

                # Entangling block: CZ on nearest-neighbour pairs (ring topology)
                # HARDWARE NOTE: CZ is native on most superconducting QPUs.
                # For linear connectivity (ibm_nairobi), ring is fine for ≤7 qubits.
                for q in range(n_qubits):
                    qml.CZ(wires=[q, (q + 1) % n_qubits])

            # --- 3. Measurement ---
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        return circuit

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def transform(self, X: np.ndarray, verbose: bool = True) -> np.ndarray:
        """
        Project feature matrix X through the quantum reservoir.

        Args:
            X:       (N, n_qubits) feature matrix (angles in [0, π]).
            verbose: Show progress bar.

        Returns:
            R: (N, n_qubits) reservoir output (⟨Z_i⟩ values in [-1, 1]).
        """
        N = X.shape[0]
        if X.shape[1] != self.n_qubits:
            raise ValueError(
                f"Input has {X.shape[1]} features but reservoir has "
                f"{self.n_qubits} qubits. Adjust --n-qubits or N_FEATURES."
            )

        R = np.zeros((N, self.n_qubits), dtype=np.float32)

        if verbose:
            from tqdm import tqdm
            iterator = tqdm(range(N), desc="Reservoir forward pass", unit="event")
        else:
            iterator = range(N)

        for i in iterator:
            R[i] = self._qnode(X[i])

        return R

    def circuit_info(self) -> dict:
        """Return circuit metadata (useful for hardware planning)."""
        # Draw the circuit for 1 sample to count resources
        x_dummy = np.zeros(self.n_qubits, dtype=np.float32)
        specs = qml.specs(self._qnode)(x_dummy)
        return {
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "gate_types": specs.get("gate_types", {}),
            "depth": specs.get("depth", "N/A"),
            "num_device_wires": specs.get("num_device_wires", self.n_qubits),
        }
