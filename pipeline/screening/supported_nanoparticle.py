"""Versioned supported-nanoparticle screening adapter."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Any, Iterator

from pipeline.screening import surface_screener

SUPPORTED_NANOPARTICLE_PROTOCOL = 'supported-nanoparticle-v1'
# Progressive normal-direction lift offsets (Å) to clear curved nanoparticle
# step/corner sites and prevent steric CH3* dissociation on initial placement.
SUPPORTED_ADSORBATE_LIFTS_A = (0.8, 1.2, 1.6)
_SUPPORTED_CLASSES = frozenset({'SupportedNanoparticle'})
_THREAD_LIFT = threading.local()
_ORIGINAL_SCREENING_SITE = surface_screener.screening_adsorption_site


def _thread_safe_screening_site(
    structure: Any, active: list[int], material: str, distance: float
):
    position, direction = _ORIGINAL_SCREENING_SITE(
        structure, active, material, distance
    )
    lift_a = getattr(_THREAD_LIFT, 'lift_A', None)
    if lift_a is not None and material in _SUPPORTED_CLASSES:
        position = position + float(lift_a) * direction
        info = getattr(structure, 'info', None)
        if isinstance(info, dict) and 'particle_diameter_nm' in info:
            _THREAD_LIFT.last_slab_info = dict(info)
    return position, direction


surface_screener.screening_adsorption_site = _thread_safe_screening_site


@contextmanager
def _lift_supported_adsorption_site(lift_A: float) -> Iterator[None]:
    """Apply the supported-particle placement correction in a thread-local scope."""
    prev = getattr(_THREAD_LIFT, 'lift_A', None)
    _THREAD_LIFT.lift_A = float(lift_A)
    try:
        yield
    finally:
        _THREAD_LIFT.lift_A = prev


def evaluate_supported_nanoparticle(
    genome: tuple[Any, ...], calculator: Any, references: dict[str, float],
    *, structure_seed: int = 0,
) -> dict[str, Any]:
    """Evaluate one supported nanoparticle with the v1 placement protocol.

    Args:
        genome: SupportedNanoparticle genome tuple.
        calculator: Atomic calculator used by the shared screener.
        references: Gas-phase reference energies.
        structure_seed: Deterministic structure replica index.

    Returns:
        Screening result tagged with the supported-nanoparticle protocol.
    """
    if not genome or genome[0] not in _SUPPORTED_CLASSES:
        raise ValueError('supported-nanoparticle adapter received another class')
    _THREAD_LIFT.last_slab_info = None
    result: dict[str, Any] = {}
    for lift_A in SUPPORTED_ADSORBATE_LIFTS_A:
        with _lift_supported_adsorption_site(lift_A):
            result = surface_screener.evaluate_candidate(
                genome, calculator, references, structure_seed=structure_seed
            )
        if result.get('valid') or result.get('error') != 'CH3 adsorbate lost molecular integrity':
            break
    slab_info = getattr(_THREAD_LIFT, 'last_slab_info', None)
    _THREAD_LIFT.last_slab_info = None
    if not isinstance(slab_info, dict):
        slab, _, _ = surface_screener.generate_structure(
            genome, structure_seed=structure_seed
        )
        slab_info = dict(slab.info)
    for key in (
        'particle_diameter_nm',
        'loading_wt_pct',
        'dispersion',
        'step_site_fraction',
        'effective_strain',
    ):
        if key in slab_info:
            result[key] = slab_info[key]
    result['screening_protocol'] = SUPPORTED_NANOPARTICLE_PROTOCOL
    return result
