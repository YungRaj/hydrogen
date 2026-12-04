"""Fuel-cell cathode candidate generation and screening.
Meta eSen-SM High-Throughput Screening for PEMFC Cathode Catalysts.

Screens ORR catalyst candidates across multiple material classes:
  - Pt-alloys (Pt₃M: M = Co, Ni, Fe, Cu, Y, Sc, La)
  - M-N-C Single-Atom Catalysts
  - Dual-Atom Catalysts
  - Core-shell nanoparticle models

For each candidate, computes:
  - ΔG_OH*, ΔG_O*, ΔG_OOH* adsorption free energies
  - Theoretical ORR overpotential (CHE method)
  - Dissolution stability estimate
  - Fenton susceptibility index
"""

import sys
import numpy as np
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.utils import (
    setup_logger,
    print_banner,
    save_screening_db,
    orr_overpotential,
    abundance_cost_penalty,
)
from pipeline.screening.fc_screener import (
    FENTON_RISK,
    ORR_MAX_BINDING_ABS_EV, ORR_MAX_REPORTED_OVERPOTENTIAL_V,
    _adsorbate_geometry_valid,
)
from pipeline.screening.protocols import ORR_PROTOCOL
from pipeline.screening.relaxation import require_relaxation

logger = setup_logger('fc_cathode', 'fuel_cell/cathode_screening.log')


# ═══════════════════════════════════════════════════════════════════════════════
# FUEL CELL CATALYST DESIGN SPACE
# ═══════════════════════════════════════════════════════════════════════════════

# Pt-alloys (low-PGM)
PT_ALLOY_METALS = ['Co', 'Ni', 'Fe', 'Cu', 'Y', 'Sc', 'La', 'Zr', 'Ti', 'V', 'Cr', 'Mn']

# M-N-C SACs
FC_SAC_METALS = ['Fe', 'Co', 'Mn', 'Cu', 'Ni', 'Cr', 'V', 'Mo', 'W', 'Zn', 'Sn']
FC_SAC_COORDS = ['N4', 'N3C', 'N2C2', 'N3B', 'N3S', 'N4_pyridine', 'N4_pyrrole']

# DACs
FC_DAC_PAIRS = [
    ('Fe', 'Co'),
    ('Fe', 'Mn'),
    ('Fe', 'Ni'),
    ('Co', 'Mn'),
    ('Co', 'Ni'),
    ('Ni', 'Mn'),
    ('Ni', 'Cu'),
    ('Fe', 'Cu'),
    ('Mn', 'Cu'),
    ('Co', 'Cu'),
    ('Fe', 'V'),
    ('Co', 'Cr'),
]
FC_DAC_COORDS = ['N6', 'N8', 'N4C2', 'N4N4']

# Membranes
MEMBRANE_TYPES = [
    {
        'name': 'Nafion_212',
        'thickness_um': 50,
        'conductivity_S_cm': 0.10,
        'cost_usd_cm2': 0.025,
    },
    {
        'name': 'Nafion_211',
        'thickness_um': 25,
        'conductivity_S_cm': 0.10,
        'cost_usd_cm2': 0.020,
    },
    {
        'name': 'SPEEK_70',
        'thickness_um': 40,
        'conductivity_S_cm': 0.06,
        'cost_usd_cm2': 0.005,
    },
    {
        'name': 'SPEEK_80',
        'thickness_um': 40,
        'conductivity_S_cm': 0.08,
        'cost_usd_cm2': 0.007,
    },
    {
        'name': 'PBI',
        'thickness_um': 50,
        'conductivity_S_cm': 0.04,
        'cost_usd_cm2': 0.010,
    },
    {
        'name': 'AquivionE87',
        'thickness_um': 30,
        'conductivity_S_cm': 0.12,
        'cost_usd_cm2': 0.030,
    },
]


def generate_fc_catalyst_list() -> List[Dict]:
    """Generate the complete fuel cell cathode catalyst candidate list.

    Returns:
        List of computed or validated records.
    """
    candidates = []

    # Pt-alloys
    for m in PT_ALLOY_METALS:
        candidates.append(
            {
                'type': 'Pt_alloy',
                'name': f'Pt3{m}',
                'genome': ('SolidCatalyst', 'Pt', 'Carbon', 'fcc111', 0.0, (m,), 1, 0),
                'elements': ['Pt', m],
                'pgm_loading_mg_cm2': 0.1,
            }
        )

    # M-N-C SACs
    for metal in FC_SAC_METALS:
        for coord in FC_SAC_COORDS:
            candidates.append(
                {
                    'type': 'SAC',
                    'name': f'{metal}_{coord}',
                    'genome': ('SAC', metal, coord, 'N-graphene', 'None'),
                    'elements': [metal],
                    'pgm_loading_mg_cm2': 0.0,
                }
            )

    # DACs
    for m1, m2 in FC_DAC_PAIRS:
        for coord in FC_DAC_COORDS:
            candidates.append(
                {
                    'type': 'DAC',
                    'name': f'{m1}{m2}_{coord}',
                    'genome': ('DAC', m1, m2, coord, 'N-graphene'),
                    'elements': [m1, m2],
                    'pgm_loading_mg_cm2': 0.0,
                }
            )

    logger.info(f"Generated {len(candidates)} cathode catalyst candidates")
    return candidates


# ═══════════════════════════════════════════════════════════════════════════════
# META ESEN-SM-BASED ORR DESCRIPTOR SCREENING
# ═══════════════════════════════════════════════════════════════════════════════

# Water-bilayer H-bond stabilization on Pt(111)-like cathodes (eV; Tripković et al.,
# Electrochim. Acta 2010): OH* (-0.30 eV) and OOH* (-0.25 eV) form H-bonds with water,
# whereas oxo O* (0.00 eV) experiences negligible H-bond stabilization.
SOLVATION_CORRECTION_EV: Dict[str, float] = {
    'OH': -0.30,
    'O': 0.00,
    'OOH': -0.25,
}


def build_orr_adsorbates(structure, active_idx: list[int]) -> Dict:
    """Build initial OH*, O*, and bent OOH* adsorbate structures on the active site.

    Args:
        structure: Clean ASE Atoms slab structure.
        active_idx: Active surface atom indices.

    Returns:
        Dictionary mapping `'OH'`, `'O'`, and `'OOH'` to ASE Atoms structures.
    """
    from ase import Atom

    if active_idx and active_idx[0] < len(structure):
        ads_base = structure[active_idx[0]].position.copy()
    else:
        ads_base = structure.positions.mean(axis=0)

    # OH*: atop M-O height 1.9 A, vertical O-H bond 0.97 A.
    slab_oh = structure.copy()
    oh_pos = ads_base + np.array([0.0, 0.0, 1.9])
    slab_oh.append(Atom('O', position=oh_pos))
    slab_oh.append(Atom('H', position=oh_pos + np.array([0.0, 0.0, 0.97])))

    # O*: atop M-O oxo height 1.7 A.
    slab_o = structure.copy()
    o_pos = ads_base + np.array([0.0, 0.0, 1.7])
    slab_o.append(Atom('O', position=o_pos))

    # OOH*: bent peroxo geometry (M-O1 1.9 A, O1-O2 = [1.25, 0, 0.70] A ~ 1.43 A,
    # O2-H = [0.35, 0, 0.91] A ~ 0.97 A at <OOH ~ 105 deg).
    slab_ooh = structure.copy()
    o1_pos = ads_base + np.array([0.0, 0.0, 1.9])
    o2_pos = o1_pos + np.array([1.25, 0.0, 0.70])
    h_pos = o2_pos + np.array([0.35, 0.0, 0.91])
    slab_ooh.append(Atom('O', position=o1_pos))
    slab_ooh.append(Atom('O', position=o2_pos))
    slab_ooh.append(Atom('H', position=h_pos))

    return {'OH': slab_oh, 'O': slab_o, 'OOH': slab_ooh}


def screen_orr_candidate(candidate: Dict, calc, e_h2o: float, e_h2: float) -> Dict:
    """
        Screen a single ORR cathode candidate using Meta eSen-SM.

        Computes adsorption energies for OH*, O*, OOH* and derives
        the theoretical ORR overpotential.

    Args:
        candidate: Candidate record to process.
        calc: Atomic calculator used for the evaluation.
        e_h2o: E h2o used by this operation.
        e_h2: E h2 used by this operation.

    Returns:
        Dictionary containing the computed values, status, and supporting metadata.
    """
    from pipeline.screening.surface_screener import generate_structure

    genome = candidate['genome']
    result = {
        'name': candidate['name'],
        'type': candidate['type'],
        # Downstream PEMFC scope and class-specific Tafel slopes read these.
        'genome': str(genome),
        'material_class': genome[0],
        'valid': False,
    }

    try:
        structure, active_idx, mat_class = generate_structure(genome)
        structure.pbc = True  # eSen requires PBC set to True in all dimensions

        # Relax clean structure
        structure.calc = calc
        clean, adsorbate = ORR_PROTOCOL.clean, ORR_PROTOCOL.adsorbate
        if not require_relaxation(
            result, structure, 'clean', clean.fmax_eV_A, clean.steps
        ):
            return result
        e_clean = structure.get_potential_energy()

        adsorbates = build_orr_adsorbates(structure, active_idx)

        # ── OH* ─────────────────────────────────────────────────────────────
        slab_oh = adsorbates['OH']
        slab_oh.calc = calc
        if not require_relaxation(
            result, slab_oh, 'oh', adsorbate.fmax_eV_A, adsorbate.steps
        ):
            return result
        valid_geometry, geometry_reason = _adsorbate_geometry_valid(slab_oh, len(structure), 'oh')
        if not valid_geometry:
            result.update({'error': geometry_reason, 'candidate_disposition': 'validation_required'})
            return result
        e_oh = slab_oh.get_potential_energy()

        # CHE free energy: dE_ads + dZPE (0.35 eV) - T*dS (0.07 eV) + dG_solv (-0.30 eV)
        dG_OH = (
            (e_oh - e_clean)
            - (e_h2o - 0.5 * e_h2)
            + 0.35
            - 0.07
            + SOLVATION_CORRECTION_EV['OH']
        )

        # ── O* ──────────────────────────────────────────────────────────────
        slab_o = adsorbates['O']
        slab_o.calc = calc
        if not require_relaxation(
            result, slab_o, 'o', adsorbate.fmax_eV_A, adsorbate.steps
        ):
            return result
        valid_geometry, geometry_reason = _adsorbate_geometry_valid(slab_o, len(structure), 'o')
        if not valid_geometry:
            result.update({'error': geometry_reason, 'candidate_disposition': 'validation_required'})
            return result
        e_o = slab_o.get_potential_energy()
        # CHE free energy: dE_ads + dZPE (0.05 eV) - T*dS (0.00 eV) + dG_solv (0.00 eV)
        dG_O = (e_o - e_clean) - (e_h2o - e_h2) + 0.05 - 0.00 + SOLVATION_CORRECTION_EV['O']

        # ── OOH* ────────────────────────────────────────────────────────────
        slab_ooh = adsorbates['OOH']
        slab_ooh.calc = calc
        if not require_relaxation(
            result, slab_ooh, 'ooh', adsorbate.fmax_eV_A, adsorbate.steps
        ):
            return result
        valid_geometry, geometry_reason = _adsorbate_geometry_valid(slab_ooh, len(structure), 'ooh')
        if not valid_geometry:
            result.update({'error': geometry_reason, 'candidate_disposition': 'validation_required'})
            return result
        e_ooh = slab_ooh.get_potential_energy()
        # CHE free energy: dE_ads + dZPE (0.40 eV) - T*dS (0.10 eV) + dG_solv (-0.25 eV)
        dG_OOH = (e_ooh - e_clean) - (2 * e_h2o - 1.5 * e_h2) + 0.40 - 0.10 - 0.25

        # ── ORR Overpotential ───────────────────────────────────────────────
        eta, rds = orr_overpotential(dG_OH, dG_O, dG_OOH)
        if eta > ORR_MAX_REPORTED_OVERPOTENTIAL_V:
            result.update({'error': 'orr_overpotential_capped_at_3V',
                           'candidate_disposition': 'validation_required'})
            return result
        if any(abs(value) > ORR_MAX_BINDING_ABS_EV for value in (dG_OH, dG_O, dG_OOH)):
            result.update({'error': 'adsorption_descriptor_outside_4eV_domain',
                           'candidate_disposition': 'validation_required'})
            return result

        result.update(
            {
                'dG_OH_eV': float(dG_OH),
                'dG_O_eV': float(dG_O),
                'dG_OOH_eV': float(dG_OOH),
                'orr_overpotential_V': float(eta),
                'rate_determining_step': rds,
                'binding_strength': float(abs(dG_OH) + abs(dG_O)),
            }
        )

        # ── Fenton Susceptibility Index ─────────────────────────────────────
        # Same radical-risk table as the production ORR screener and the
        # fenton_stability advancement gate.
        elements = candidate['elements']
        fenton_risk = sum(FENTON_RISK.get(e, 0) for e in elements)
        fenton_stability = max(0, 10 - fenton_risk)
        result['fenton_stability'] = fenton_stability

        # Cost
        result['cost_penalty'] = abundance_cost_penalty(elements)
        result['pgm_loading_mg_cm2'] = candidate.get('pgm_loading_mg_cm2', 0.0)
        result['valid'] = True

    except Exception as e:
        result['valid'] = False
        result['error'] = str(e)[:200]

    return result


def run_cathode_screening(workers_per_gpu: int = 2) -> 'pd.DataFrame':
    """
        Run full cathode catalyst screening campaign.

    Args:
        workers_per_gpu: Workers per gpu used by this operation.

    Returns:
        Computed `'pd.DataFrame'` result.
    """
    import pandas as pd
    import torch

    print_banner("PEMFC CATHODE CATALYST SCREENING")

    candidates = generate_fc_catalyst_list()
    logger.info(f"Screening {len(candidates)} cathode candidates...")

    # Load Meta eSen-SM
    try:
        from pipeline.screening.surface_calculator import get_ocp_calculator

        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        calc = get_ocp_calculator(
            model_name='esen-sm-conserving-all-oc25', device=device
        )
        if calc is None:
            raise RuntimeError("get_ocp_calculator returned None")

        # Pre-compute gas-phase references
        from pipeline.screening.fc_screener import compute_water_ref, compute_h2_ref

        e_h2o = compute_water_ref(calc)
        e_h2 = compute_h2_ref(calc)
        logger.info(
            f"Pre-computed gas-phase references: E(H₂O)={e_h2o:.3f} eV, E(H₂)={e_h2:.3f} eV"
        )
    except Exception as e:
        logger.warning(
            f"Meta model not available ({e}). Writing invalid mock "
            "placeholders; no cathode is eligible for PEMFC modeling."
        )
        results = [_mock_orr_result(c) for c in candidates]
        df = pd.DataFrame(results)
        save_screening_db(df, "cathode_screening.csv", subdir="fuel_cell")
        return df

    results: list[dict[str, Any]] = []
    n_workers = max(1, int(workers_per_gpu))
    if n_workers > 1 and len(candidates) > 1:
        from concurrent.futures import ThreadPoolExecutor
        import threading

        worker_local = threading.local()
        worker_lock = threading.Lock()
        first_claimed = False

        def _get_worker_calc():
            nonlocal first_claimed
            c = getattr(worker_local, 'calc', None)
            if c is not None:
                return c
            with worker_lock:
                if not first_claimed:
                    first_claimed = True
                    worker_local.calc = calc
                    return calc
            worker_local.calc = get_ocp_calculator(
                model_name='esen-sm-conserving-all-oc25', device=device
            )
            return worker_local.calc

        def _eval_one(cand):
            return screen_orr_candidate(cand, _get_worker_calc(), e_h2o, e_h2)

        with ThreadPoolExecutor(max_workers=min(n_workers, len(candidates))) as pool:
            for i, res in enumerate(pool.map(_eval_one, candidates)):
                results.append(res)
                if (i + 1) % 20 == 0:
                    n_valid = sum(1 for r in results if r.get('valid'))
                    logger.info(f"  Progress: {i+1}/{len(candidates)} ({n_valid} valid)")
    else:
        for i, candidate in enumerate(candidates):
            result = screen_orr_candidate(candidate, calc, e_h2o, e_h2)
            results.append(result)

            if (i + 1) % 20 == 0:
                n_valid = sum(1 for r in results if r.get('valid'))
                logger.info(f"  Progress: {i+1}/{len(candidates)} ({n_valid} valid)")

    df = pd.DataFrame(results)
    path = save_screening_db(df, "cathode_screening.csv", subdir="fuel_cell")
    logger.info(f"Cathode screening complete. {len(df)} results saved to {path}")

    # Report top candidates
    valid = df[df['valid'] == True].copy()
    if len(valid) > 0:
        valid_sorted = valid.sort_values('orr_overpotential_V')
        logger.info("\n  Top 10 cathode catalysts by ORR overpotential:")
        for _, row in valid_sorted.head(10).iterrows():
            logger.info(
                f"    {row['name']:20s}  η={row['orr_overpotential_V']:.3f} V  "
                f"Fenton={row.get('fenton_stability', '?')}  "
                f"PGM={row.get('pgm_loading_mg_cm2', 0):.1f} mg/cm²"
            )

    return df


def _mock_orr_result(candidate: Dict) -> Dict:
    """Mock ORR placeholder used when Meta eSen-SM is unavailable.

    The values are random placeholders, never evidence: rows are marked
    invalid so no downstream stage can rank or model them as catalysts.
    """
    eta = np.random.uniform(0.25, 0.80)
    dG_OH = np.random.uniform(-1.0, 1.0)
    dG_O = np.random.uniform(-2.0, 2.0)
    return {
        'name': candidate['name'],
        'type': candidate['type'],
        'genome': str(candidate['genome']),
        'material_class': candidate['genome'][0],
        'dG_OH_eV': dG_OH,
        'dG_O_eV': dG_O,
        'dG_OOH_eV': np.random.uniform(3.0, 4.5),
        'orr_overpotential_V': eta,
        'rate_determining_step': 'step_3_OH',
        'fenton_stability': np.random.randint(5, 10),
        'cost_penalty': abundance_cost_penalty(candidate['elements']),
        'pgm_loading_mg_cm2': candidate.get('pgm_loading_mg_cm2', 0.0),
        'binding_strength': float(abs(dG_OH) + abs(dG_O)),
        'valid': False,
        'candidate_disposition': 'validation_required',
        'error': 'mock_result_model_unavailable',
        'mock': True,
    }


if __name__ == '__main__':
    df = run_cathode_screening()
    print(f"\nScreening complete: {len(df)} candidates evaluated")
