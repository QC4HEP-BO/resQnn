"""
utils/hardware.py

Hardware readiness utilities.

Covers:
  - Shot noise estimation for expectation values
  - Transpilation advice for IBM Quantum native gates
  - Circuit depth after transpilation (rough estimate)
  - Job submission checklist
"""

import numpy as np


# ------------------------------------------------------------------
# Shot noise estimation
# ------------------------------------------------------------------

def shot_noise_std(n_shots: int, n_qubits: int) -> float:
    """
    Estimate the standard deviation of a single ⟨Z_i⟩ measurement
    due to finite shot sampling.

    For a Pauli-Z expectation value ⟨Z⟩ = p_0 - p_1, the variance is
    Var[⟨Z⟩] ≈ (1 - ⟨Z⟩²) / n_shots ≤ 1 / n_shots.
    Worst case (⟨Z⟩ = 0): std = 1 / √n_shots.

    Args:
        n_shots:  Number of measurement shots per circuit execution.
        n_qubits: Number of qubits (informational only here).

    Returns:
        Worst-case std of a single ⟨Z_i⟩ estimate.
    """
    return 1.0 / np.sqrt(n_shots)


def recommended_shots(target_std: float = 0.02) -> int:
    """
    Return the number of shots needed to achieve a target std on ⟨Z_i⟩.

    Rule of thumb: n_shots = 1 / target_std².
    For target_std=0.02, this gives 2500 shots.
    """
    return int(np.ceil(1.0 / target_std**2))


# ------------------------------------------------------------------
# Transpilation notes
# ------------------------------------------------------------------

def transpilation_summary(n_qubits: int, n_layers: int) -> str:
    """
    Return a human-readable summary of expected post-transpilation circuit
    depth on a typical IBM Quantum superconducting device.

    Rough estimates based on IBM Quantum transpiler benchmarks (2024):
      - Each CZ gate → ~2 CNOT gates (basis change) → depth += 2
      - Each RX/RZ → depth += 1
      - AngleEmbedding (n_qubits RX) → depth += 1

    HARDWARE NOTE: Actual depth depends on qubit connectivity and
    transpiler optimisation level. Always run:
        from qiskit import transpile
        qc_t = transpile(qc, backend, optimization_level=3)
        print(qc_t.depth())
    before submitting.
    """
    # Per layer: n_qubits rotations (3 gates each) + n_qubits CZ pairs
    # CZ → 2 CNOT equivalent in depth terms
    rotations_depth = n_layers * 3
    entangle_depth = n_layers * 2  # CZ → 2 CNOT
    embedding_depth = 1
    total_estimated = embedding_depth + rotations_depth + entangle_depth

    lines = [
        "=" * 50,
        "  Hardware readiness checklist",
        "=" * 50,
        f"  Qubits:                   {n_qubits}",
        f"  Reservoir layers:         {n_layers}",
        f"  Estimated circuit depth:  ~{total_estimated} (pre-transpile)",
        f"  Expected depth on IBM Q:  ~{total_estimated * 2} (post-transpile, opt. 3)",
        "",
        "  Gate inventory per circuit:",
        f"    RX / RZ rotations:      {n_layers * n_qubits * 3 + n_qubits}",
        f"    CZ gates:               {n_layers * n_qubits}",
        "",
        "  Shot noise (worst case):",
        f"    @ 1024 shots: std ≈ {shot_noise_std(1024, n_qubits):.4f} per ⟨Z_i⟩",
        f"    @ 4096 shots: std ≈ {shot_noise_std(4096, n_qubits):.4f} per ⟨Z_i⟩",
        f"    Recommended shots for std<0.02: {recommended_shots(0.02)}",
        "",
        "  Connectivity:",
        "    Ring topology (q_i — q_{i+1}) is compatible with:",
        "    ibm_nairobi (7q), ibm_oslo (7q).",
        "    For >7 qubits use a heavy-hex device (ibm_cairo, ibm_hanoi).",
        "",
        "  HARDWARE NOTE: steps before submitting a job:",
        "    1. pip install pennylane-qiskit qiskit-ibm-runtime",
        "    2. export IBM_QUANTUM_TOKEN=<your_token>",
        "    3. Use small shot-based validation samples; do not train on hardware.",
        "    4. Monitor jobs at https://quantum.ibm.com/jobs",
        "=" * 50,
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------
# Convenience: print full readiness report
# ------------------------------------------------------------------

def print_hardware_report(n_qubits: int, n_layers: int) -> None:
    print(transpilation_summary(n_qubits, n_layers))
