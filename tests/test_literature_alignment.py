"""Literature-alignment contract tests across reactors, electrochemistry, PEMFC, TEA, and catalyst classes."""

from __future__ import annotations

import math
from pathlib import Path
import random

import pytest


def test_methane_equilibrium_matches_tabulated_literature() -> None:
    """Verify 1-bar CH4 <=> C(gr) + 2 H2 equilibrium matches Muradov / NIST tables."""
    from pipeline.reactors.equilibrium import (
        TABULATED_X_CH4_1BAR,
        equilibrium_ch4_conversion_tp,
    )

    for temp_k, x_tab in sorted(TABULATED_X_CH4_1BAR.items()):
        x_calc = equilibrium_ch4_conversion_tp(temp_k, 100000.0, 1.0)
        assert math.isclose(x_calc, x_tab, abs_tol=1e-6), (temp_k, x_calc, x_tab)

    # Le Chatelier: higher pressure lowers conversion; inert dilution raises conversion
    x_1bar = equilibrium_ch4_conversion_tp(1000.0, 100000.0, 1.0)
    x_5bar = equilibrium_ch4_conversion_tp(1000.0, 500000.0, 1.0)
    x_dilute = equilibrium_ch4_conversion_tp(1000.0, 100000.0, 0.5)
    assert x_5bar < x_1bar < x_dilute


def test_pbr_adiabatic_quench_and_multi_feedstock_ordering(tmp_path: Path) -> None:
    """Verify endothermic adiabatic cooling and C3H8 > C2H6 > CH4 reactivity ordering."""
    pytest.importorskip('cantera')
    from pipeline.reactors.feedstocks import (
        adapt_reactor_result_to_feedstock,
        resolve_feedstock,
    )
    from pipeline.reactors.mechanisms import CandidateKinetics, write_full_mechanism
    from pipeline.reactors.models import simulate_pbr
    from pipeline.reactors.reactor_core import ReactorConfig

    mech = write_full_mechanism(
        'ni_fe_co_hea_lit',
        kinetics=CandidateKinetics(
            methane_activation_eV=0.75,
            genome=('HEA', ('Fe', 'Co', 'Ni', 'Cr', 'Cu'), 'fcc', '111', 0),
            material_class='HEA',
        ),
        off_site_carbon=True,
        output_dir=tmp_path,
    )
    pbr_iso = simulate_pbr(
        ReactorConfig(
            catalyst_name='ni_fe_co_hea_lit',
            mechanism_file=str(mech),
            T_inlet_K=1100.0,
            P_inlet_Pa=303975.0,
            isothermal=True,
        )
    )
    pbr_adi = simulate_pbr(
        ReactorConfig(
            catalyst_name='ni_fe_co_hea_lit',
            mechanism_file=str(mech),
            T_inlet_K=1100.0,
            P_inlet_Pa=303975.0,
            isothermal=False,
        )
    )
    assert pbr_iso['thermal_mode'] == 'isothermal_energy_disabled'
    assert pbr_adi['thermal_mode'] == 'adiabatic_coupled_energy'
    assert pbr_adi['exit_T_K'] < 950.0  # endothermic CH4 cracking cools the bed
    assert pbr_adi['CH4_conversion'] < pbr_iso['CH4_conversion']

    # Weaker C-C / secondary C-H bonds yield C3H8 >= C2H6 > CH4 conversion
    x_ch4 = adapt_reactor_result_to_feedstock(pbr_iso, resolve_feedstock('CH4'))[
        'single_pass_feedstock_conversion'
    ]
    x_c2h6 = adapt_reactor_result_to_feedstock(pbr_iso, resolve_feedstock('C2H6'))[
        'single_pass_feedstock_conversion'
    ]
    x_c3h8 = adapt_reactor_result_to_feedstock(pbr_iso, resolve_feedstock('C3H8'))[
        'single_pass_feedstock_conversion'
    ]
    assert x_c3h8 >= x_c2h6 > x_ch4


def test_mmbcr_bi_ni_selectivity_and_c2_branching(tmp_path: Path) -> None:
    """Verify Bi-Ni molten-metal bubble column matches Upham et al. (Science 2017) selectivity."""
    pytest.importorskip('cantera')
    from pipeline.reactors.mechanisms import write_full_mechanism
    from pipeline.reactors.models import simulate_mmbcr
    from pipeline.reactors.reactor_core import ReactorConfig

    mech = write_full_mechanism('bi_ni_lit', E_act_CH4=0.55, output_dir=tmp_path)
    res = simulate_mmbcr(
        ReactorConfig(
            catalyst_name='bi_ni_lit',
            mechanism_file=str(mech),
            T_inlet_K=1273.15,
            catalyst_E_act_eV=0.55,
        )
    )
    assert res['CH4_conversion'] > 0.20
    assert res['H2_selectivity'] >= 0.95
    assert 0.0 < res['C2_carbon_selectivity'] <= 0.08


def test_pemfc_ptc_and_tea_match_doe_and_parkinson_bands() -> None:
    """Verify Pt/C PEMFC polarization and CH4 pyrolysis TEA fall within published bands."""
    from pipeline.economics.tea import estimate_scenario_range
    from pipeline.fuel_cell.pemfc import PEMFCConfig, simulate_pemfc

    pem = simulate_pemfc(PEMFCConfig(T_K=353.15, orr_overpotential_V=0.35))
    assert 1.05 <= pem['OCV_wet_V'] <= 1.22
    assert 0.40 <= float(pem['rated_power_W_cm2'] or 0.0) <= 0.85
    assert pem['peak_power_W_cm2'] >= 0.80

    tea = estimate_scenario_range(
        0.90,
        temperature_K=1273.15,
        solid_c_selectivity=0.97,
        h2_selectivity=0.985,
        compression_delta_p_bar=0.5,
    )
    opt = tea['estimates']['optimistic']['h2_cost_usd_kg']
    base = tea['estimates']['base']['h2_cost_usd_kg']
    cons = tea['estimates']['conservative']['h2_cost_usd_kg']
    gross_base = tea['estimates']['base']['gross_h2_cost_usd_kg']
    assert 1.20 <= gross_base <= 2.50  # Parkinson et al. (EES 2019) / DOE gross LCOH
    assert opt < base < cons
    assert base < gross_base  # solid carbon co-product credit reduces net LCOH


def test_electrochemical_zero_overpotential_and_advanced_catalyst_gating() -> None:
    """Verify Butler-Volmer zero-current at equilibrium and advanced catalyst class encoding/gating."""
    from pipeline.electrochemistry.native_models import (
        coupled_electrochemical_operating_point,
    )
    from pipeline.search.design_space import (
        encode_genome,
        generate_supported_nanoparticle_genome,
    )
    from pipeline.search.scope import (
        APPLICATION_PEMFC,
        APPLICATION_PYROLYSIS,
        phase_stable_at_application_T,
    )

    random.seed(42)
    ec_eq = coupled_electrochemical_operating_point(
        {
            'catalyst_E_act_eV': 0.55,
            'T_K': 823.15,
            'P_Pa': 506625.0,
            'electrode_area_m2': 1.8,
            'applied_potential_V': 0.02,
        }
    )
    assert ec_eq['anode_overpotential_V'] == pytest.approx(0.0, abs=1e-6)
    assert ec_eq['current_density_A_cm2'] == pytest.approx(0.0, abs=1e-9)
    assert ec_eq['CH4_conversion'] == pytest.approx(0.0, abs=1e-9)

    # SupportedNanoparticle encodes with non-zero features
    snp = generate_supported_nanoparticle_genome()
    enc = encode_genome(snp)
    assert int((enc != 0.0).sum()) >= 5

    # High-T phase-stability gates: HEA passes, MXene/Perovskite/Te-melt are out of scope
    hea = ('HEA', ('Fe', 'Co', 'Ni', 'Cr', 'Cu'), 'fcc', '111', 0)
    te_melt = ('MoltenMetal', 'Te', 'Ti', 0.10, 750)
    assert phase_stable_at_application_T(hea, application=APPLICATION_PYROLYSIS, T_K=1100.0)['status'] == 'candidate'
    assert phase_stable_at_application_T(te_melt, application=APPLICATION_PYROLYSIS, T_K=1100.0)['status'] == 'out_of_scope'
    assert phase_stable_at_application_T(te_melt, application=APPLICATION_PEMFC, T_K=353.15)['status'] == 'out_of_scope'
