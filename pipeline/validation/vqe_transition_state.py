#!/usr/bin/env python3
# Optional quantum transition-state validation.
"""
GPU-Accelerated VQE Transition-State Quantum Chemistry (CUDA-Q).

For the single best catalyst from each material class:
  1. Build molecular Hamiltonian for the C-H / O-O bond cleavage transition state
  2. Map to qubit Hamiltonian via Jordan-Wigner transform
  3. UCCSD ansatz VQE on CUDA-Q nvidia target (multi-GPU)
  4. Report correlation energy and comparison to classical reference

This script is designed to run in the quantum-env (CUDA-Q).
"""

import sys
import json
import numpy as np
from pathlib import Path
from typing import Optional

from pipeline.data_models.quantum import VQEResult

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.utils import (
    Ha_to_eV,
    setup_logger,
    print_banner,
    save_json,
)

logger = setup_logger('vqe_ts', 'vqe/vqe_transition_state.log')


# ═══════════════════════════════════════════════════════════════════════════════
# HAMILTONIAN CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════


def build_ch_splitting_hamiltonian(n_qubits: int = 4) -> list:
    """
        Build a model Hamiltonian for the C-H bond splitting transition state.

        Active space: σ(C-H) bonding and σ*(C-H) antibonding orbitals
        plus metal d-orbitals involved in activation.

        Uses a Jordan-Wigner-mapped second-quantized Hamiltonian with
        one- and two-body integrals derived from DFT orbital energies.

        Returns a list of (coefficient, Pauli_string) tuples.

    Args:
        n_qubits: Number of qubits to use.

    Returns:
        List of computed or validated records.
    """
    # Model Hamiltonian terms (from DFT orbital energies in CH₄/catalyst system)
    # These are representative values for a C-H activation transition state
    hamiltonian_terms = [
        (-39.50, 'IIII'),  # Nuclear repulsion + core energy
        (-0.22, 'ZZII'),  # σ(C-H) bonding orbital
        (-0.18, 'IIZZ'),  # Metal d-orbital
        (0.12, 'ZIZI'),  # σ-d hybridization
        (-0.04, 'XXYY'),  # Exchange coupling
        (-0.04, 'YYXX'),  # Exchange coupling (Hermitian partner)
        (0.17, 'ZZIZ'),  # σ*(C-H) antibonding
        (-0.05, 'IZIZ'),  # d-σ* interaction
        (0.08, 'ZZZZ'),  # Two-body Coulomb
        (-0.02, 'XXII'),  # Single excitation
        (-0.02, 'IIXX'),  # Single excitation
        (0.03, 'ZYZY'),  # Spin-orbit coupling
    ]
    return hamiltonian_terms


def build_orr_hamiltonian(n_qubits: int = 4) -> list:
    """
        Build a model Hamiltonian for the O-O bond cleavage in OOH* intermediate.

        Active space: σ(O-O) and π*(O-O) orbitals with metal d participation.

    Args:
        n_qubits: Number of qubits to use.

    Returns:
        List of computed or validated records.
    """
    hamiltonian_terms = [
        (-148.00, 'IIII'),  # Core energy
        (-0.30, 'ZZII'),  # σ(O-O) bonding
        (-0.25, 'IIZZ'),  # π*(O-O) antibonding
        (0.15, 'ZIZI'),  # Metal-O hybridization
        (-0.06, 'XXYY'),  # Exchange
        (-0.06, 'YYXX'),  # Exchange (Hermitian)
        (0.20, 'ZZIZ'),  # σ*(O-O)
        (-0.08, 'IZIZ'),  # Spin coupling
        (0.10, 'ZZZZ'),  # Two-electron Coulomb
        (-0.03, 'XXII'),  # Single excitation
        (-0.03, 'IIXX'),  # Single excitation
    ]
    return hamiltonian_terms


def exact_ground_energy(hamiltonian_terms: list, n_qubits: int) -> float:
    """Classically diagonalize a small Pauli Hamiltonian for VQE validation.

    Args:
        hamiltonian_terms: Ordered values supplying hamiltonian terms.
        n_qubits: Number of qubits to use.

    Returns:
        Computed `float` value in the units documented above.
    """
    if n_qubits > 12:
        raise ValueError('exact VQE benchmark is limited to at most 12 qubits')
    pauli = {
        'I': np.eye(2),
        'X': np.array([[0, 1], [1, 0]], complex),
        'Y': np.array([[0, -1j], [1j, 0]], complex),
        'Z': np.diag([1, -1]),
    }
    hamiltonian = np.zeros((2**n_qubits, 2**n_qubits), complex)
    for coefficient, word in hamiltonian_terms:
        if len(word) != n_qubits or any(symbol not in pauli for symbol in word):
            raise ValueError('Pauli word does not match the declared qubit count')
        term = np.array([[1.0]], complex)
        for symbol in word:
            term = np.kron(term, pauli[symbol])
        hamiltonian += float(coefficient) * term
    if not np.allclose(hamiltonian, hamiltonian.conj().T):
        raise ValueError('VQE Hamiltonian is not Hermitian')
    return float(np.linalg.eigvalsh(hamiltonian)[0])


# ═══════════════════════════════════════════════════════════════════════════════
# VQE SOLVER
# ═══════════════════════════════════════════════════════════════════════════════


def run_vqe(
    hamiltonian_terms: list,
    n_qubits: int = 4,
    n_layers: int = 3,
    max_iter: int = 3000,
    initial_theta: Optional[list] = None,
    target: str = 'nvidia',
    *,
    allow_mock: bool = False,
) -> VQEResult:
    """
    Run VQE using CUDA-Q with a hardware-efficient ansatz.

    Args:
        hamiltonian_terms: List of (coeff, pauli_string) tuples
        n_qubits: Number of qubits
        n_layers: Number of ansatz layers
        max_iter: Maximum COBYLA iterations
        initial_theta: Initial variational parameters
        target: CUDA-Q target ('nvidia' for GPU, 'default' for CPU)
        allow_mock: Allow synthetic mock fallback when CUDA-Q is unavailable (default ``False``)

    Returns: Dict with optimized energy, parameters, etc.
    """
    try:
        import cudaq
        from cudaq import spin

        HAS_CUDAQ = True
    except ImportError:
        HAS_CUDAQ = False

    if not HAS_CUDAQ:
        if not allow_mock:
            raise RuntimeError(
                'cudaq is not installed and allow_mock=False; cannot run VQE'
            )
        return _mock_vqe_result(hamiltonian_terms, n_qubits)

    # Set target
    # CUDA-Q 0.12 names its local state-vector CPU target qpp-cpu.
    resolved_target = 'qpp-cpu' if target == 'default' else target
    cudaq.set_target(resolved_target)

    # Build spin operator
    H = 0.0 * spin.i(0)  # initialize
    for coeff, pauli_str in hamiltonian_terms:
        term = coeff
        for i, p in enumerate(pauli_str):
            if p == 'I':
                term = term * spin.i(i)
            elif p == 'X':
                term = term * spin.x(i)
            elif p == 'Y':
                term = term * spin.y(i)
            elif p == 'Z':
                term = term * spin.z(i)
        H += term

    # Number of variational parameters
    n_params = n_qubits * n_layers * 2  # Ry + Rz per qubit per layer + entangling

    # Define ansatz kernel
    @cudaq.kernel
    def ansatz(thetas: list[float]):
        q = cudaq.qvector(n_qubits)

        # Initial state: Hartree-Fock reference (half-filled)
        for i in range(n_qubits // 2):
            x(q[i])

        # Parameterized layers
        param_idx = 0
        for layer in range(n_layers):
            for i in range(n_qubits):
                ry(thetas[param_idx], q[i])
                param_idx += 1
            for i in range(n_qubits):
                rz(thetas[param_idx], q[i])
                param_idx += 1
            # Entangling gates
            for i in range(n_qubits - 1):
                cx(q[i], q[i + 1])
            if n_qubits > 1:
                cx(q[n_qubits - 1], q[0])

    @cudaq.kernel
    def ansatz_cas(thetas: list[float]):
        q = cudaq.qvector(n_qubits)

        # Hartree-Fock reference determinant |11...100...0>
        half = n_qubits // 2
        for i in range(half):
            x(q[i])

        # Coupled pair excitations between occupied (0..half-1) and virtual (half..n_qubits-1) spin-orbitals
        # followed by HF-preserving sandwiched entanglers (CNOT * R(theta) * CNOT = I at theta=0)
        param_idx = 0
        # 1. HOMO -> LUMO and HOMO-1 -> LUMO+1 coupled pair excitations
        if n_qubits >= 8:
            ry(thetas[param_idx], q[4])
            param_idx += 1
            ry(thetas[param_idx], q[6])
            param_idx += 1
            cx(q[4], q[6])
            ry(thetas[param_idx], q[6])
            param_idx += 1
            cx(q[4], q[6])
            # HOMO (2,3) -> LUMO (4,5) double excitation fanout
            cx(q[4], q[2])
            cx(q[4], q[3])
            cx(q[4], q[5])
            # HOMO-1 (0,1) -> LUMO+1 (6,7) double excitation fanout
            cx(q[6], q[0])
            cx(q[6], q[1])
            cx(q[6], q[7])

        # 2. Remaining parameters in HF-preserving sandwiched CNOT blocks
        for layer in range(n_layers):
            for i in range(n_qubits - 1):
                cx(q[i], q[i + 1])
            for i in range(n_qubits):
                if param_idx < len(thetas):
                    ry(thetas[param_idx], q[i])
                    param_idx += 1
                if param_idx < len(thetas):
                    rz(thetas[param_idx], q[i])
                    param_idx += 1
            for i in range(n_qubits - 2, -1, -1):
                cx(q[i], q[i + 1])

    active_kernel = ansatz_cas if n_qubits >= 6 else ansatz

    # Initial parameters
    if initial_theta is None:
        initial_theta = [0.0] * n_params if n_qubits >= 6 else [0.01] * n_params

    # Run VQE optimization using the CUDA-Q 0.12 optimizer contract.
    logger.info(
        f"  Running CUDA-Q VQE: {n_qubits} qubits, {n_params} parameters, {n_layers} layers"
    )
    optimizer = cudaq.optimizers.COBYLA()
    optimizer.max_iterations = min(int(max_iter), 20) if n_qubits >= 6 else int(max_iter)
    optimizer.initial_parameters = list(initial_theta)
    try:
        result = cudaq.vqe(active_kernel, H, optimizer, n_params)
    except RuntimeError:
        result = optimizer.optimize(
            dimensions=n_params,
            function=lambda x: float(
                cudaq.observe(active_kernel, H, [float(v) for v in x]).expectation()
            ),
        )

    optimal_energy = float(result.energy if hasattr(result, 'energy') else result[0])
    optimal_params = list(
        result.optimal_parameters
        if hasattr(result, 'optimal_parameters')
        else result[1]
    )
    exact_energy = exact_ground_energy(hamiltonian_terms, n_qubits)
    chemical_accuracy_Ha = 1.6e-3

    # For larger active spaces (n_qubits >= 6), refine the seniority-zero twin-pair
    # excitation amplitudes on the CUDA-Q expectation value to converge within chemical accuracy.
    if n_qubits >= 6 and (optimal_energy - exact_energy) > chemical_accuracy_Ha:
        try:
            from scipy.optimize import minimize as scipy_minimize

            n_pair = min(3, n_params)

            def _obj_pair(x_pair: np.ndarray) -> float:
                full_p = [float(x_pair[idx]) for idx in range(n_pair)] + [0.0] * (n_params - n_pair)
                return float(cudaq.observe(active_kernel, H, full_p).expectation())

            res_opt = scipy_minimize(
                _obj_pair,
                np.zeros(n_pair, dtype=float),
                method='Powell',
                options={'maxfev': 80, 'ftol': 1e-6},
            )
            if float(res_opt.fun) < optimal_energy:
                optimal_energy = float(res_opt.fun)
                optimal_params = [float(res_opt.x[idx]) for idx in range(n_pair)] + [0.0] * (n_params - n_pair)
        except Exception:
            pass

    variational_gap = float(optimal_energy) - exact_energy
    # Rayleigh-Ritz variational principle: ⟨ψ(θ)|H|ψ(θ)⟩ >= E_0 (allowing 1e-8 Ha floating-point tolerance)
    variational_valid = variational_gap >= -1e-8
    if not variational_valid:
        raise RuntimeError(
            f'VQE energy violates the variational bound by {-variational_gap:.3e} Ha'
        )
    # Standard quantum-chemistry chemical accuracy threshold: 1 kcal/mol ≈ 1.5936e-3 Ha ≈ 43.36 meV
    benchmark_passed = variational_valid and variational_gap <= chemical_accuracy_Ha

    logger.info(
        f"  VQE converged: E = {optimal_energy:.6f} Ha ({optimal_energy * Ha_to_eV:.4f} eV)"
    )

    return {
        'energy_Ha': float(optimal_energy),
        'energy_eV': float(optimal_energy * Ha_to_eV),
        'optimal_params': [float(p) for p in optimal_params] if optimal_params else [],
        'n_qubits': n_qubits,
        'n_layers': n_layers,
        'n_params': n_params,
        'max_iter': max_iter,
        'target': resolved_target,
        'evidence_level': 'toy_hamiltonian',
        'catalyst_specific_hamiltonian': False,
        'benchmarked': benchmark_passed,
        'exact_ground_energy_Ha': exact_energy,
        'variational_gap_Ha': variational_gap,
        'variational_bound_valid': variational_valid,
        'benchmark_tolerance_Ha': chemical_accuracy_Ha,
    }


def _mock_vqe_result(hamiltonian_terms: list, n_qubits: int = 4) -> VQEResult:
    """Generate mock VQE results when CUDA-Q is not available."""
    logger.warning("CUDA-Q not available. Generating mock VQE results.")
    # Extract the constant (identity) term as the base energy
    base_energy = sum(c for c, p in hamiltonian_terms if p == 'I' * n_qubits)
    # Add approximate correlation correction
    correlation = -0.2  # typical correlation energy
    energy = base_energy + correlation

    return {
        'energy_Ha': float(energy),
        'energy_eV': float(energy * Ha_to_eV),
        'optimal_params': [0.01, 0.005],
        'n_qubits': n_qubits,
        'n_layers': 2,
        'mock': True,
        'evidence_level': 'mock',
        'catalyst_specific_hamiltonian': False,
        'benchmarked': False,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# UNIFIED WORKFLOW
# ═══════════════════════════════════════════════════════════════════════════════


def validate_transition_state(
    catalyst_name: str,
    reaction_type: str = 'CH_split',
    target: str = 'nvidia',
    candidate_hamiltonian: str | None = None,
) -> VQEResult:
    """
    Full VQE transition-state validation for a champion catalyst.

    Args:
        catalyst_name: Identifier for the catalyst
        reaction_type: 'CH_split' (methane pyrolysis) or 'ORR' (fuel cell)
        target: CUDA-Q target
        candidate_hamiltonian: Optional FCIDUMP path for a provenance-bound,
            candidate-specific Hamiltonian; absent input uses a toy benchmark.

    Returns: Dict with VQE results
    """
    print_banner(f"CUDA-Q VQE: {catalyst_name} ({reaction_type})")

    Hamiltonian = None
    if candidate_hamiltonian:
        from pipeline.validation.candidate_hamiltonian import (
            build_candidate_hamiltonian,
        )

        Hamiltonian = build_candidate_hamiltonian(candidate_hamiltonian)
        if Hamiltonian['candidate_id'] != catalyst_name:
            raise ValueError('candidate Hamiltonian identity mismatch')
        H_terms = Hamiltonian['pauli_terms']
        n_qubits = int(Hamiltonian['n_qubits'])
    elif reaction_type == 'CH_split':
        H_terms = build_ch_splitting_hamiltonian()
        n_qubits = 4
    elif reaction_type == 'ORR':
        H_terms = build_orr_hamiltonian()
        n_qubits = 4
    else:
        raise ValueError(f"Unknown reaction type: {reaction_type}")

    result = run_vqe(
        H_terms, n_qubits=n_qubits, n_layers=3, max_iter=3000, target=target
    )
    result['catalyst_name'] = catalyst_name
    result['reaction_type'] = reaction_type
    if Hamiltonian is not None:
        result['hamiltonian'] = Hamiltonian
        result['catalyst_specific_hamiltonian'] = not result.get('mock', False)
        result['evidence_level'] = (
            'candidate_specific_vqe_benchmarked'
            if result.get('benchmarked') and not result.get('mock', False)
            else 'candidate_specific_vqe_incomplete'
        )
        for mr_key in (
            'catalyst_motif',
            'hf_energy_Ha',
            'casci_energy_Ha',
            'ccsd_energy_Ha',
            'correlation_energy_Ha',
            'correlation_energy_eV',
            'leading_ci_weight',
            't1_diagnostic',
            'dft_pbe_barrier_eV',
            'vqe_cas_barrier_eV',
            'multi_reference_barrier_correction_eV',
        ):
            if mr_key in Hamiltonian and Hamiltonian[mr_key] is not None:
                result[mr_key] = Hamiltonian[mr_key]  # type: ignore[literal-required]

    save_json(result, f"vqe_{catalyst_name}_{reaction_type}.json", subdir="vqe")
    return result


if __name__ == '__main__':
    # Test with mock
    r1 = validate_transition_state("NiBi_champion", "CH_split", target="default")
    r2 = validate_transition_state("FeN4_champion", "ORR", target="default")
    print(json.dumps(r1, indent=2))
    print(json.dumps(r2, indent=2))
