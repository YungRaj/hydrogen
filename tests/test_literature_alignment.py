"""Literature-alignment contract tests across reactors, electrochemistry, PEMFC, TEA, and catalyst classes.

Every test cites the peer-reviewed literature, DOIs, and reference links used to
verify physical, chemical, and techno-economic behavior.
"""

from __future__ import annotations

import math
from pathlib import Path
import random

import pytest


def test_methane_equilibrium_matches_tabulated_literature() -> None:
    """Verify 1-bar CH4 <=> C(gr) + 2 H2 equilibrium matches tabulated literature and Le Chatelier trends.

    References:
        - Sánchez-Bastardo, N.; Schlögl, R.; Ruland, H. Ind. Eng. Chem. Res. 2021, 60, 11855-11881.
          https://doi.org/10.1021/acs.iecr.1c01679
        - Alves, L. et al. Renew. Sustain. Energy Rev. 2021, 137, 110465.
          https://doi.org/10.1016/j.rser.2020.110465
        - NIST Chemistry WebBook (H2 thermochemistry):
          https://webbook.nist.gov/cgi/cbook.cgi?ID=C1333740&Mask=1
    """
    from pipeline.reactors.equilibrium import (
        TABULATED_X_CH4_1BAR,
        equilibrium_ch4_conversion_tp,
    )

    for temp_k, x_tab in sorted(TABULATED_X_CH4_1BAR.items()):
        x_calc = equilibrium_ch4_conversion_tp(temp_k, 100000.0, 1.0)
        assert math.isclose(x_calc, x_tab, abs_tol=1e-6), (temp_k, x_calc, x_tab)

    # Le Chatelier (1 -> 2 gas moles): higher pressure lowers X_eq; inert dilution raises X_eq
    x_1bar = equilibrium_ch4_conversion_tp(1000.0, 100000.0, 1.0)
    x_5bar = equilibrium_ch4_conversion_tp(1000.0, 500000.0, 1.0)
    x_sub = equilibrium_ch4_conversion_tp(1000.0, 50000.0, 1.0)
    x_dilute = equilibrium_ch4_conversion_tp(1000.0, 100000.0, 0.5)
    assert x_5bar < x_1bar < x_sub
    assert x_1bar < x_dilute


def test_pbr_adiabatic_quench_and_multi_feedstock_ordering(tmp_path: Path) -> None:
    """Verify endothermic adiabatic cooling and C3H8 >= C2H6 > CH4 reactivity ordering.

    References:
        - Bengaard, H. S. et al. J. Catal. 2002, 209, 365-384 (Ni(111) CH4 activation).
          https://doi.org/10.1006/jcat.2002.3579
        - Gili, A. et al. ACS Catal. 2019, 9, 6999-7011 (carbon filament growth on Ni).
          https://doi.org/10.1021/acscatal.9b00733
        - Xu, M. et al. Appl. Catal. A 2021, 611, 117967 (structure sensitivity & C selectivity).
          https://doi.org/10.1016/j.apcata.2020.117967
    """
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
    x_by_feed = {
        fk: adapt_reactor_result_to_feedstock(pbr_iso, resolve_feedstock(fk))
        for fk in ('CH4', 'C2H6', 'C3H8', 'biogas', 'associated_gas', 'C10H20_PE')
    }
    assert (
        x_by_feed['C3H8']['single_pass_feedstock_conversion']
        >= x_by_feed['C2H6']['single_pass_feedstock_conversion']
        > x_by_feed['CH4']['single_pass_feedstock_conversion']
    )
    assert x_by_feed['C10H20_PE']['solid_C_selectivity'] > 0.90


def test_fluidized_bed_circulating_outfeed_and_kunii_levenspiel(tmp_path: Path) -> None:
    """Verify circulating carbon removal sustains conversion and Kunii-Levenspiel exceeds pure bypass.

    References:
        - Ermakova, M. A.; Ermakov, D. Yu. Catal. Today 2002, 77, 225-235.
          https://doi.org/10.1016/S0920-5861(02)00248-1
        - Takenaka, S. et al. Appl. Catal. A 2001, 217, 137-146 (Ni catalyst lifetime).
          https://doi.org/10.1016/S0926-860X(01)00593-2
        - Amin, A.; Epling, W. S.; Croiset, E. Ind. Eng. Chem. Res. 2011, 50, 12460-12470.
          https://doi.org/10.1021/ie201194z
    """
    pytest.importorskip('cantera')
    from pipeline.reactors.mechanisms import CandidateKinetics, write_full_mechanism
    from pipeline.reactors.models import simulate_fluidized_bed
    from pipeline.reactors.reactor_core import ReactorConfig

    mech = write_full_mechanism(
        'ni_fe_co_fb_lit',
        kinetics=CandidateKinetics(
            methane_activation_eV=0.75,
            genome=('HEA', ('Fe', 'Co', 'Ni', 'Cr', 'Cu'), 'fcc', '111', 0),
            material_class='HEA',
        ),
        off_site_carbon=False,
        output_dir=tmp_path,
    )
    fb_low = simulate_fluidized_bed(
        ReactorConfig(
            catalyst_name='ni_fe_co_fb_lit',
            mechanism_file=str(mech),
            T_inlet_K=1100.0,
            fluidized_mode='circulating',
            circulating_carbon_removal_rate_1_s=0.05,
        )
    )
    fb_high = simulate_fluidized_bed(
        ReactorConfig(
            catalyst_name='ni_fe_co_fb_lit',
            mechanism_file=str(mech),
            T_inlet_K=1100.0,
            fluidized_mode='circulating',
            circulating_carbon_removal_rate_1_s=0.5,
        )
    )
    assert fb_high['CH4_conversion'] >= fb_low['CH4_conversion']
    assert (
        fb_high['kunii_levenspiel_coupled_CH4_conversion']
        > fb_high['CH4_conversion']
    )


def test_mmbcr_bi_ni_and_cu_bi_selectivity_and_temperature_trend(tmp_path: Path) -> None:
    """Verify molten-metal bubble column selectivity, C2 branching, and temperature scaling.

    References:
        - Upham, D. C. et al. Science 2017, 358, 917-921 (Ni-Bi molten metal CH4 pyrolysis).
          https://doi.org/10.1126/science.aao5023
        - Palmer, C. et al. ACS Catal. 2019, 9, 8337-8345 (Cu-Bi molten alloy catalysis).
          https://doi.org/10.1021/acscatal.9b01833
        - Chen, L. et al. Science 2023, 381, 857-861 (ternary NiMo-Bi liquid alloy).
          https://doi.org/10.1126/science.adh8872
        - Rahimi, N. et al. Carbon 2019, 151, 181-191 (solid carbon recovery in bubble columns).
          https://doi.org/10.1016/j.carbon.2019.05.041
    """
    pytest.importorskip('cantera')
    from pipeline.reactors.mechanisms import write_full_mechanism
    from pipeline.reactors.models import simulate_mmbcr
    from pipeline.reactors.reactor_core import ReactorConfig

    mech_bini = write_full_mechanism('bi_ni_lit', E_act_CH4=0.55, output_dir=tmp_path)
    res_1200 = simulate_mmbcr(
        ReactorConfig(
            catalyst_name='bi_ni_lit',
            mechanism_file=str(mech_bini),
            T_inlet_K=1200.0,
            catalyst_E_act_eV=0.55,
        )
    )
    res_1273 = simulate_mmbcr(
        ReactorConfig(
            catalyst_name='bi_ni_lit',
            mechanism_file=str(mech_bini),
            T_inlet_K=1273.15,
            catalyst_E_act_eV=0.55,
        )
    )
    assert res_1273['CH4_conversion'] > res_1200['CH4_conversion'] > 0.10
    assert res_1273['H2_selectivity'] >= 0.95
    assert 0.0 < res_1273['C2_carbon_selectivity'] <= 0.08


def test_pemfc_ptc_spinel_and_co_poisoning_benchmarks() -> None:
    """Verify PEMFC polarization, humidity/CO sensitivity, and high-activity cathode gains.

    References:
        - Nørskov, J. K. et al. J. Phys. Chem. B 2004, 108, 17886-17892 (ORR CHE / volcano).
        - Springer, T. E.; Zawodzinski, T. A.; Gottesfeld, S. J. Electrochem. Soc. 1991, 138, 2334.
        - Jiao, K. et al. Nature 2021 / Rev. Mater. 2021 (high-power-density PEMFC design).
          https://doi.org/10.1038/s41578-021-00291-y
        - Proietti, E. et al. Nat. Commun. 2011 / Science 2011 (PGM-free cathode benchmarks).
          https://doi.org/10.1126/science.1200832
    """
    from pipeline.fuel_cell.pemfc import PEMFCConfig, simulate_pemfc

    pem_pt = simulate_pemfc(PEMFCConfig(T_K=353.15, orr_overpotential_V=0.35))
    pem_spinel = simulate_pemfc(
        PEMFCConfig(
            cathode_catalyst='Spinel_NiCoW',
            T_K=353.15,
            orr_overpotential_V=0.1591,
            cathode_loading_mg_cm2=0.0,
        )
    )
    pem_co = simulate_pemfc(
        PEMFCConfig(T_K=353.15, orr_overpotential_V=0.35, co_ppm=20.0)
    )

    assert 1.05 <= pem_pt['OCV_wet_V'] <= 1.22
    assert 0.40 <= float(pem_pt['rated_power_W_cm2'] or 0.0) <= 0.85
    assert pem_pt['peak_power_W_cm2'] >= 0.80
    assert pem_spinel['peak_power_W_cm2'] > pem_pt['peak_power_W_cm2']
    assert pem_co['peak_power_W_cm2'] < pem_pt['peak_power_W_cm2']


def test_coupled_reactor_psa_pemfc_and_tea_bands() -> None:
    """Verify Reactor -> PSA -> PEMFC CO-slip sensitivity and CH4 pyrolysis TEA cost bands.

    References:
        - Parkinson, B. et al. Energy Environ. Sci. 2019, 12, 19-40 (turquoise H2 TEA).
        - Sánchez-Bastardo, N.; Schlögl, R.; Ruland, H. Ind. Eng. Chem. Res. 2021, 60, 11855-11881.
          https://doi.org/10.1021/acs.iecr.1c01679
        - Abdollahi, M. R.; Nathan, G. J.; Jafarian, M. Energies 2024, 17, 290.
          https://doi.org/10.3390/en17020290
    """
    from pipeline.economics.tea import estimate_scenario_range
    from pipeline.fuel_cell.stack import couple_reactor_to_pemfc_stack

    tea = estimate_scenario_range(
        0.90,
        temperature_K=1273.15,
        solid_c_selectivity=0.97,
        h2_selectivity=0.985,
        compression_delta_p_bar=0.5,
    )
    tea_high_dp = estimate_scenario_range(
        0.90,
        temperature_K=1273.15,
        solid_c_selectivity=0.97,
        h2_selectivity=0.985,
        compression_delta_p_bar=4.0,
    )
    tea_low_h2 = estimate_scenario_range(
        0.90,
        temperature_K=1273.15,
        solid_c_selectivity=0.97,
        h2_selectivity=0.75,
        compression_delta_p_bar=0.5,
    )
    opt = tea['estimates']['optimistic']['h2_cost_usd_kg']
    base = tea['estimates']['base']['h2_cost_usd_kg']
    cons = tea['estimates']['conservative']['h2_cost_usd_kg']
    gross_base = tea['estimates']['base']['gross_h2_cost_usd_kg']
    assert 1.20 <= gross_base <= 2.50
    assert opt < base < cons
    assert base < gross_base
    assert tea_high_dp['estimates']['base']['h2_cost_usd_kg'] > base
    assert tea_low_h2['estimates']['base']['h2_cost_usd_kg'] > base

    clean = couple_reactor_to_pemfc_stack(
        {
            'reactor_type': 'PBR',
            'T_K': 1100.0,
            'single_pass_CH4_conversion': 0.78,
            'H2_selectivity': 0.96,
            'C2_carbon_selectivity': 0.03,
            'exit_x_CO': 0.18,
            'ergun_delta_p_bar': 0.8,
        },
        cathode_catalyst='Spinel_NiCoW',
        orr_overpotential_V=0.1591,
        psa_co_rejection=0.99985,
        feedstock='biogas',
    )
    poor_psa = couple_reactor_to_pemfc_stack(
        {
            'reactor_type': 'PBR',
            'T_K': 1100.0,
            'single_pass_CH4_conversion': 0.78,
            'H2_selectivity': 0.96,
            'C2_carbon_selectivity': 0.03,
            'exit_x_CO': 0.18,
            'ergun_delta_p_bar': 0.8,
        },
        cathode_catalyst='Pt/C',
        orr_overpotential_V=0.35,
        psa_co_rejection=0.90,
        feedstock='biogas',
    )
    assert clean['post_psa_co_ppm'] < poor_psa['post_psa_co_ppm']
    assert clean['stack_net_power_kW'] > poor_psa['stack_net_power_kW']
    assert clean['well_to_power_lhv_efficiency'] > poor_psa['well_to_power_lhv_efficiency']


def test_electrochemical_zero_overpotential_ntec_and_advanced_catalyst_gating() -> None:
    """Verify Butler-Volmer zero-current at equilibrium, NTEC shear regimes, and phase gating.

    References:
        - Akri, M. et al. Nat. Commun. 2019, 10, 5181 (atomically dispersed Ni coke resistance).
          https://doi.org/10.1038/s41467-019-12843-w
        - Scheiblehner, D. et al. Metals 2023, 13, 1310 (molten Cu-Ni-Sn CH4 pyrolysis).
          https://doi.org/10.3390/met13071310
        - Greeley, J.; Mavrikakis, M. J. Phys. Chem. B 2005, 109, 3460-3471 (SAA H adsorption).
          https://doi.org/10.1021/jp046540q
    """
    from pipeline.electrochemistry.native_models import (
        coupled_electrochemical_operating_point,
        coupled_ntec_operating_point,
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

    ntec_high = coupled_ntec_operating_point(
        {
            'catalyst_E_act_eV': 0.55,
            'T_K': 473.15,
            'P_Pa': 506625.0,
            'interface_area_m2': 2.7,
            'shear_rate_s': 1200.0,
        }
    )
    ntec_low = coupled_ntec_operating_point(
        {
            'catalyst_E_act_eV': 0.55,
            'T_K': 473.15,
            'P_Pa': 506625.0,
            'interface_area_m2': 2.7,
            'shear_rate_s': 0.05,
        }
    )
    assert ntec_high['detachment_regime'] == 'detaching'
    assert ntec_low['detachment_regime'] == 'fouling'
    assert ntec_high['CH4_conversion'] > ntec_low['CH4_conversion']

    # SupportedNanoparticle encodes with non-zero features
    snp = generate_supported_nanoparticle_genome()
    enc = encode_genome(snp)
    assert int((enc != 0.0).sum()) >= 5

    # High-T phase-stability gates: HEA/SAC pass, volatile Te-melt is out of scope
    hea = ('HEA', ('Fe', 'Co', 'Ni', 'Cr', 'Cu'), 'fcc', '111', 0)
    te_melt = ('MoltenMetal', 'Te', 'Ti', 0.10, 750)
    assert phase_stable_at_application_T(hea, application=APPLICATION_PYROLYSIS, T_K=1100.0)['status'] == 'candidate'
    assert phase_stable_at_application_T(te_melt, application=APPLICATION_PYROLYSIS, T_K=1100.0)['status'] == 'out_of_scope'
    assert phase_stable_at_application_T(te_melt, application=APPLICATION_PEMFC, T_K=353.15)['status'] == 'out_of_scope'
