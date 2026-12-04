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


def test_catalyst_class_reactor_applicability_and_phase_scope_matrix() -> None:
    """Verify full 15-class x 6-reactor applicability, off-site carbon gating, and phase scope.

    References:
        - Baker, R. T. K. et al. J. Catal. 1972, 26, 51-62 (filament nucleation on Ni/Fe/Co).
          https://doi.org/10.1016/0021-9517(72)90032-2
        - Helveg, S. et al. Nature 2004, 427, 426-429 (in situ TEM nanofibre growth).
          https://doi.org/10.1038/nature02278
        - Akri, M. et al. Nat. Commun. 2019, 10, 5181 (isolated SAC sites resist coking).
          https://doi.org/10.1038/s41467-019-12843-w
        - Joubert, J.-M. et al. J. Alloys Compd. 2021, 862, 158163 (hydride decomposition).
          https://doi.org/10.1016/j.jallcom.2020.158163
        - Hupp, J. T.; Farha, O. K. et al. Energy Environ. Sci. 2022 (MOF pyrolysis >= 550 C).
          https://doi.org/10.1039/d2ee01010k
        - Upham, D. C. et al. Science 2017, 358, 917-921 (molten-metal bubble column).
          https://doi.org/10.1126/science.aao5023
    """
    from pipeline.reactors.mechanisms import off_site_carbon_allowed
    from pipeline.reactors.modes import REACTOR_MODELS, reactor_applicability
    from pipeline.search.scope import (
        APPLICATION_PEMFC,
        APPLICATION_PYROLYSIS,
        pemfc_cathode_scope,
        phase_stable_at_application_T,
    )

    representative_genomes: dict[str, tuple] = {
        'SolidCatalyst': ('SolidCatalyst', 'Ni', 'Al2O3', '111', 0.0, ('None',), 0),
        'SupportedNanoparticle': ('SupportedNanoparticle', 'Ni', 'Al2O3', 'cuboctahedron', 3.0, 0.0, ('None',), 0),
        'HEA': ('HEA', ('Fe', 'Co', 'Ni', 'Cr', 'Cu'), 'fcc', '111', 0),
        'SAA': ('SAA', 'Pt', 'Ni', '111', 0.0),
        'SAC': ('SAC', 'Ni', 'N4', 'NG', 'None', 0.0),
        'DAC': ('DAC', 'Ni', 'Fe', 'N6', 'NG', 0.0),
        'MAXPhase': ('MAXPhase', 'Ti', 'Al', 'C', 2, 'None', 0.0),
        'Spinel': ('Spinel', 'Ni', 'Co', 'O4', 'octahedra', 'None', 0.0),
        'MetalFreeCarbon': ('MetalFreeCarbon', 'pyridinic', 'SW', 'edge', 0.0),
        'MoltenMetal': ('MoltenMetal', 'Bi', 'Ni', 0.27, 1273),
        'MetalHydride': ('MetalHydride', 'LaNi5', 'AB5', 0.0),
        'MOF': ('MOF', 'Zr', 'BDC', 'UiO-66', 0.0),
        'COF': ('COF', 'imine', '2D', 1.5, 0.0),
        'MXene': ('MXene', 'Ti', 'C', 'O', 'None', 0.0),
        'Perovskite': ('Perovskite', 'La', 'Ni', 'O3', 0.0),
    }
    in_scope_pyrolysis_solid = {
        'SolidCatalyst', 'SupportedNanoparticle', 'HEA', 'SAA',
        'SAC', 'DAC', 'MAXPhase', 'Spinel', 'MetalFreeCarbon',
    }
    out_of_scope_pyrolysis = {'MetalHydride', 'MOF', 'COF', 'MXene', 'Perovskite'}
    out_of_scope_pemfc = {'MetalHydride', 'MoltenMetal'}
    nanoparticle_off_site = {'SolidCatalyst', 'SupportedNanoparticle', 'HEA', 'SAA'}

    assert set(representative_genomes) == (
        in_scope_pyrolysis_solid | out_of_scope_pyrolysis | {'MoltenMetal'}
    )
    assert set(REACTOR_MODELS) == {'PFR', 'PBR', 'Fluidized', 'MMBCR', 'NTEC', 'Electrochemical'}

    for cls, genome in representative_genomes.items():
        # Reactor bed/interface applicability across all 6 reactor types
        for rtype in ('PFR', 'PBR', 'Fluidized'):
            ok, _ = reactor_applicability(rtype, cls)
            assert ok is (cls != 'MoltenMetal'), (rtype, cls)
        mmbcr_ok, _ = reactor_applicability('MMBCR', cls)
        assert mmbcr_ok is (cls == 'MoltenMetal'), cls
        assert reactor_applicability('NTEC', cls) == (True, None)
        assert reactor_applicability('Electrochemical', cls) == (True, None)

        # Pyrolysis high-T phase stability (ADR 0001)
        pyr_scope = phase_stable_at_application_T(
            genome, application=APPLICATION_PYROLYSIS, T_K=1100.0
        )
        expected_pyr = 'out_of_scope' if cls in out_of_scope_pyrolysis else 'candidate'
        assert pyr_scope['status'] == expected_pyr, (cls, pyr_scope)

        # PEMFC cathode scope (353.15 K)
        if cls != 'SupportedNanoparticle':
            pem_scope = pemfc_cathode_scope(genome)
            expected_pem = 'out_of_scope' if cls in out_of_scope_pemfc else 'candidate'
            assert pem_scope['status'] == expected_pem, (cls, pem_scope)

        # Baker/Helveg off-site carbon nucleation gate
        assert off_site_carbon_allowed(genome, cls) is (cls in nanoparticle_off_site), cls


def test_thermocatalytic_reactors_all_in_scope_catalyst_classes(tmp_path: Path) -> None:
    """Verify PFR, PBR, and Fluidized Bed behavior across all 9 in-scope solid catalyst classes.

    References:
        - Bengaard, H. S. et al. J. Catal. 2002, 209, 365-384 (Ni CH4 activation).
          https://doi.org/10.1006/jcat.2002.3579
        - Xu, M. et al. Appl. Catal. A 2021, 611, 117967 (structure sensitivity & C selectivity).
          https://doi.org/10.1016/j.apcata.2020.117967
        - Akri, M. et al. Nat. Commun. 2019, 10, 5181 (atomically dispersed active sites).
          https://doi.org/10.1038/s41467-019-12843-w
        - Ermakova, M. A.; Ermakov, D. Yu. Catal. Today 2002, 77, 225-235 (fluidized CH4 cracking).
          https://doi.org/10.1016/S0920-5861(02)00248-1
        - Sánchez-Bastardo, N.; Schlögl, R.; Ruland, H. Ind. Eng. Chem. Res. 2021, 60, 11855-11881.
          https://doi.org/10.1021/acs.iecr.1c01679
    """
    pytest.importorskip('cantera')
    from pipeline.reactors.equilibrium import equilibrium_ch4_conversion_tp
    from pipeline.reactors.mechanisms import CandidateKinetics, write_full_mechanism
    from pipeline.reactors.models import (
        simulate_fluidized_bed,
        simulate_pbr,
        simulate_pfr,
    )
    from pipeline.reactors.reactor_core import (
        CLASS_SITE_UTILIZATION_FACTOR,
        ReactorConfig,
    )

    in_scope_classes: list[tuple[str, tuple]] = [
        ('SolidCatalyst', ('SolidCatalyst', 'Ni', 'Al2O3', '111', 0.0, ('None',), 0)),
        ('SupportedNanoparticle', ('SupportedNanoparticle', 'Ni', 'Al2O3', 'cuboctahedron', 3.0, 0.0, ('None',), 0)),
        ('HEA', ('HEA', ('Fe', 'Co', 'Ni', 'Cr', 'Cu'), 'fcc', '111', 0)),
        ('SAA', ('SAA', 'Pt', 'Ni', '111', 0.0)),
        ('SAC', ('SAC', 'Ni', 'N4', 'NG', 'None', 0.0)),
        ('DAC', ('DAC', 'Ni', 'Fe', 'N6', 'NG', 0.0)),
        ('MAXPhase', ('MAXPhase', 'Ti', 'Al', 'C', 2, 'None', 0.0)),
        ('Spinel', ('Spinel', 'Ni', 'Co', 'O4', 'octahedra', 'None', 0.0)),
        ('MetalFreeCarbon', ('MetalFreeCarbon', 'pyridinic', 'SW', 'edge', 0.0)),
    ]
    x_eq_1100 = equilibrium_ch4_conversion_tp(1100.0, 101325.0, 1.0)
    pbr_conv_by_class: dict[str, float] = {}

    for cls, genome in in_scope_classes:
        mech = write_full_mechanism(
            f'mat_{cls.lower()}',
            kinetics=CandidateKinetics(
                methane_activation_eV=0.75,
                genome=genome,
                material_class=cls,
            ),
            output_dir=tmp_path,
        )
        cfg_base = dict(
            catalyst_name=f'mat_{cls.lower()}',
            material_class=cls,
            mechanism_file=str(mech),
            T_inlet_K=1100.0,
            P_inlet_Pa=101325.0,
        )
        res_pfr = simulate_pfr(ReactorConfig(**cfg_base, reactor_type='PFR'))
        res_pbr = simulate_pbr(ReactorConfig(**cfg_base, reactor_type='PBR'))
        res_fb = simulate_fluidized_bed(
            ReactorConfig(**cfg_base, reactor_type='Fluidized', fluidized_mode='circulating')
        )

        for label, res in (('PFR', res_pfr), ('PBR', res_pbr), ('Fluidized', res_fb)):
            # PBR Ergun pressure drop lowers exit P and shifts Le Chatelier equilibrium upward;
            # gas-phase C2 byproducts also add ~0.5% above pure CH4 -> C(gr) + 2 H2 equilibrium.
            p_exit = (
                max(101325.0 - float(res.get('ergun_delta_p_bar', 0.0)) * 1e5, 10000.0)
                if label == 'PBR'
                else 101325.0
            )
            x_eq_local = equilibrium_ch4_conversion_tp(1100.0, p_exit, 1.0)
            assert 0.0 < res['CH4_conversion'] <= max(x_eq_1100, x_eq_local) + 0.015, (
                cls, label, res['CH4_conversion'], x_eq_local
            )
            assert res['H2_selectivity'] >= 0.90, (cls, label, res['H2_selectivity'])

        assert res_pbr['ergun_delta_p_bar'] > 0.0, cls
        assert res_fb['kunii_levenspiel_coupled_CH4_conversion'] > res_fb['CH4_conversion'], cls
        pbr_conv_by_class[cls] = float(res_pbr['CH4_conversion'])

    # Lower active-site density classes (CLASS_SITE_UTILIZATION_FACTOR) produce monotonically
    # lower conversion at identical intrinsic E_act = 0.75 eV
    ordered_by_utilization = ('SolidCatalyst', 'MAXPhase', 'Spinel', 'DAC', 'SAC', 'MetalFreeCarbon')
    for hi, lo in zip(ordered_by_utilization, ordered_by_utilization[1:]):
        assert CLASS_SITE_UTILIZATION_FACTOR[hi] > CLASS_SITE_UTILIZATION_FACTOR[lo]
        assert pbr_conv_by_class[hi] > pbr_conv_by_class[lo], (hi, lo, pbr_conv_by_class)


def test_mmbcr_molten_alloy_catalog_and_solid_exclusion(tmp_path: Path) -> None:
    """Verify MMBCR activity ordering across molten alloys and exclusion of solid catalyst classes.

    References:
        - Upham, D. C. et al. Science 2017, 358, 917-921 (Ni-Bi molten metal CH4 pyrolysis).
          https://doi.org/10.1126/science.aao5023
        - Palmer, C. et al. ACS Catal. 2019, 9, 8337-8345 (Cu-Bi molten alloy catalysis).
          https://doi.org/10.1021/acscatal.9b01833
        - Chen, L. et al. Science 2023, 381, 857-861 (ternary NiMo-Bi liquid alloy).
          https://doi.org/10.1126/science.adh8872
        - Le, B. T. et al. AIChE J. 2024 (1-D MMBCR bubble-column model).
          https://doi.org/10.1002/aic.18540
    """
    pytest.importorskip('cantera')
    from pipeline.reactors.mechanisms import write_full_mechanism
    from pipeline.reactors.models import simulate_mmbcr
    from pipeline.reactors.modes import reactor_applicability
    from pipeline.reactors.reactor_core import ReactorConfig

    molten_benchmarks = [
        ('nimo_bi_proxy', 0.50),
        ('bi_ni_upham', 0.55),
        ('cu_bi_palmer', 0.70),
        ('sn_low_activity', 1.10),
    ]
    conversions: list[float] = []
    for name, e_act in molten_benchmarks:
        mech = write_full_mechanism(name, E_act_CH4=e_act, output_dir=tmp_path)
        res = simulate_mmbcr(
            ReactorConfig(
                reactor_type='MMBCR',
                catalyst_name=name,
                material_class='MoltenMetal',
                mechanism_file=str(mech),
                T_inlet_K=1273.15,
                catalyst_E_act_eV=e_act,
            )
        )
        assert res['H2_selectivity'] >= 0.94, (name, res['H2_selectivity'])
        conversions.append(float(res['CH4_conversion']))

    assert conversions[0] > conversions[1] > conversions[2] > conversions[3] > 0.0

    for solid_cls in ('SolidCatalyst', 'HEA', 'SAC', 'DAC', 'Spinel', 'MetalFreeCarbon'):
        ok, _ = reactor_applicability('MMBCR', solid_cls)
        assert not ok, solid_cls


def test_ntec_and_electrochemical_across_all_catalyst_classes() -> None:
    """Verify NTEC (473 K) and Electrochemical (353 K aqueous, 823 K molten) across catalyst barrier bands.

    References:
        - Alves, L. et al. Renew. Sustain. Energy Rev. 2021, 137, 110465 (non-thermal/electrochemical).
          https://doi.org/10.1016/j.rser.2020.110465
        - Sánchez-Bastardo, N.; Schlögl, R.; Ruland, H. Ind. Eng. Chem. Res. 2021, 60, 11855-11881.
          https://doi.org/10.1021/acs.iecr.1c01679
    """
    from pipeline.electrochemistry.native_models import (
        coupled_electrochemical_operating_point,
        coupled_ntec_operating_point,
    )
    from pipeline.reactors.modes import reactor_applicability

    representative_e_act = [
        ('SAC', 0.45),
        ('HEA', 0.55),
        ('SAA', 0.65),
        ('SolidCatalyst', 0.75),
        ('Spinel', 0.85),
        ('MetalFreeCarbon', 1.05),
    ]
    ntec_x: list[float] = []
    ec_molten_j: list[float] = []
    ec_aq_j: list[float] = []

    for cls, e_act in representative_e_act:
        assert reactor_applicability('NTEC', cls) == (True, None)
        assert reactor_applicability('Electrochemical', cls) == (True, None)

        ntec_res = coupled_ntec_operating_point(
            {'catalyst_E_act_eV': e_act, 'T_K': 473.15, 'P_Pa': 506625.0, 'shear_rate_s': 1200.0}
        )
        ec_molten = coupled_electrochemical_operating_point(
            {'catalyst_E_act_eV': e_act, 'T_K': 823.15, 'P_Pa': 506625.0, 'applied_potential_V': 0.65}
        )
        ec_aq = coupled_electrochemical_operating_point(
            {'catalyst_E_act_eV': e_act, 'T_K': 353.15, 'P_Pa': 253312.5, 'applied_potential_V': 0.85}
        )

        assert ntec_res['detachment_regime'] == 'detaching'
        assert 0.0 < float(ntec_res['CH4_conversion']) <= 1.0
        assert float(ec_molten['current_density_A_cm2']) > 0.0
        assert float(ec_aq['current_density_A_cm2']) > 0.0

        ntec_x.append(float(ntec_res['CH4_conversion']))
        ec_molten_j.append(float(ec_molten['current_density_A_cm2']))
        ec_aq_j.append(float(ec_aq['current_density_A_cm2']))

    # Lower activation barrier monotonically improves NTEC and Electrochemical performance
    assert all(a >= b for a, b in zip(ntec_x, ntec_x[1:])) and ntec_x[0] > ntec_x[-1]
    assert all(a >= b for a, b in zip(ec_molten_j, ec_molten_j[1:])) and ec_molten_j[0] > ec_molten_j[-1]
    assert all(a >= b for a, b in zip(ec_aq_j, ec_aq_j[1:])) and ec_aq_j[0] > ec_aq_j[-1]


def test_pemfc_all_12_admissible_cathode_classes_and_orr_volcano() -> None:
    """Verify CHE ORR volcano legs and PEMFC polarization/stack coupling across all 12 cathode classes.

    References:
        - Nørskov, J. K. et al. J. Phys. Chem. B 2004, 108, 17886-17892 (ORR CHE Sabatier volcano).
        - Proietti, E. et al. Science 2011, 332, 1075-1079 (PGM-free Fe-N-C cathode).
          https://doi.org/10.1126/science.1200832
        - Jiao, K. et al. Nat. Rev. Mater. 2021, 6, 603-619 (high-power-density PEMFC design).
          https://doi.org/10.1038/s41578-021-00291-y
        - Greeley, J.; Mavrikakis, M. J. Phys. Chem. B 2005, 109, 3460-3471 (alloy surface trends).
          https://doi.org/10.1021/jp046540q
    """
    from pipeline.fuel_cell.pemfc import PEMFCConfig, simulate_pemfc
    from pipeline.fuel_cell.stack import couple_reactor_to_pemfc_stack
    from pipeline.search.scope import DIRECT_PEMFC_CATHODE_CLASSES, pemfc_cathode_scope
    from pipeline.utils import orr_overpotential

    # CHE ORR Sabatier volcano: optimum near dG_OH = 0.86 eV; strong/weak binding raise eta
    eta_opt, _ = orr_overpotential(0.86, 1.72, 4.06)
    eta_strong, rds_strong = orr_overpotential(0.45, 0.90, 3.65)
    eta_weak, rds_weak = orr_overpotential(1.25, 2.50, 4.45)
    assert eta_opt < eta_strong and eta_opt < eta_weak
    assert rds_strong in ('step_3_OH', 'step_4_H2O')
    assert rds_weak == 'step_1_OOH'

    cathode_benchmarks: list[tuple[str, tuple, float, float]] = [
        ('Spinel', ('Spinel', 'Ni', 'Co', 'O4', 'octahedra', 'None', 0.0), 0.16, 0.0),
        ('SAC', ('SAC', 'Fe', 'N4', 'NG', 'None', 0.0), 0.24, 0.0),
        ('DAC', ('DAC', 'Fe', 'Co', 'N6', 'NG', 0.0), 0.26, 0.0),
        ('HEA', ('HEA', ('Pt', 'Pd', 'Co', 'Ni', 'Cu'), 'fcc', '111', 0), 0.28, 0.05),
        ('SAA', ('SAA', 'Pt', 'Ni', '111', 0.0), 0.30, 0.05),
        ('SolidCatalyst', ('SolidCatalyst', 'Pt', 'C', '111', 0.0, ('None',), 0), 0.35, 0.10),
        ('Perovskite', ('Perovskite', 'La', 'Co', 'O3', 0.0), 0.38, 0.0),
        ('MXene', ('MXene', 'Ti', 'C', 'O', 'None', 0.0), 0.40, 0.0),
        ('MAXPhase', ('MAXPhase', 'Ti', 'Al', 'C', 2, 'None', 0.0), 0.42, 0.0),
        ('MOF', ('MOF', 'Fe', 'BDC', 'MIL-100', 0.0), 0.45, 0.0),
        ('COF', ('COF', 'imine', '2D', 1.5, 0.0), 0.48, 0.0),
        ('MetalFreeCarbon', ('MetalFreeCarbon', 'pyridinic', 'SW', 'edge', 0.0), 0.52, 0.0),
    ]
    assert {row[0] for row in cathode_benchmarks} == set(DIRECT_PEMFC_CATHODE_CLASSES)

    peak_powers_by_cls: dict[str, float] = {}
    pgm_free_powers: list[float] = []
    for cls, genome, eta_v, loading in cathode_benchmarks:
        assert pemfc_cathode_scope(genome)['status'] == 'candidate', cls
        pem = simulate_pemfc(
            PEMFCConfig(
                cathode_catalyst=cls,
                T_K=353.15,
                orr_overpotential_V=eta_v,
                cathode_loading_mg_cm2=loading,
            )
        )
        assert 1.05 <= pem['OCV_wet_V'] <= 1.22, cls
        assert pem['peak_power_W_cm2'] > 0.20, cls
        p_peak = float(pem['peak_power_W_cm2'])
        peak_powers_by_cls[cls] = p_peak
        if loading == 0.0:
            pgm_free_powers.append(p_peak)

        coupled = couple_reactor_to_pemfc_stack(
            {
                'reactor_type': 'PBR',
                'T_K': 1100.0,
                'single_pass_CH4_conversion': 0.80,
                'H2_selectivity': 0.97,
                'C2_carbon_selectivity': 0.02,
                'exit_x_CO': 0.0,
                'ergun_delta_p_bar': 0.5,
            },
            cathode_catalyst=cls,
            orr_overpotential_V=eta_v,
            cathode_loading_mg_cm2=loading,
        )
        assert float(coupled['stack_net_power_kW']) > 0.0, cls

    # At fixed PGM-free loading (0.0), lower ORR overpotential monotonically increases peak power
    assert all(a > b for a, b in zip(pgm_free_powers, pgm_free_powers[1:]))
    assert peak_powers_by_cls['Spinel'] > peak_powers_by_cls['SolidCatalyst'] > peak_powers_by_cls['MetalFreeCarbon']


def test_tos_deactivation_filament_yield_and_regeneration_cycles(tmp_path: Path) -> None:
    """Verify Baker/Helveg filament vs encapsulation TOS bands and PBR regeneration cycling.

    References:
        - Baker, R. T. K. et al. J. Catal. 1972, 26, 51-62 (filament nucleation).
          https://doi.org/10.1016/0021-9517(72)90032-2
        - Helveg, S. et al. Nature 2004, 427, 426-429 (step-edge graphene growth).
          https://doi.org/10.1038/nature02278
        - Snoeck, J.-W.; Froment, G. F.; Fowles, M. J. Catal. 1997, 169, 240-262.
          https://doi.org/10.1006/jcat.1997.1634
        - Takenaka, S. et al. Appl. Catal. A 2001, 217, 137-146 (Ni/SiO2 TOS lifetime).
          https://doi.org/10.1016/S0926-860X(01)00593-2
        - Amin, A.; Epling, W. S.; Croiset, E. Ind. Eng. Chem. Res. 2011, 50, 12460-12470.
          https://doi.org/10.1021/ie201194z
        - Akri, M. et al. Nat. Commun. 2019, 10, 5181 (isolated SAC sites lack off-site filament path).
          https://doi.org/10.1038/s41467-019-12843-w
    """
    pytest.importorskip('cantera')
    from pipeline.reactors.carbon_accounting import (
        NI_FILAMENT_YIELD_BAND_G_C_PER_G_NI_H,
        NI_TOS_LIFETIME_BAND_H,
    )
    from pipeline.reactors.mechanisms import CandidateKinetics, write_full_mechanism
    from pipeline.reactors.models import (
        simulate_fluidized_bed,
        simulate_pbr,
        simulate_pfr,
    )
    from pipeline.reactors.reactor_core import ReactorConfig

    ni_genome = ('SolidCatalyst', 'Ni', 'SiO2', '111', 0.0, ('None',), 0)
    mech_ni = write_full_mechanism(
        'ni111_tos_lit',
        kinetics=CandidateKinetics(
            methane_activation_eV=1.00,
            genome=ni_genome,
            material_class='SolidCatalyst',
        ),
        output_dir=tmp_path,
    )
    pfr_ni = simulate_pfr(
        ReactorConfig(
            reactor_type='PFR',
            catalyst_name='ni111_tos_lit',
            material_class='SolidCatalyst',
            mechanism_file=str(mech_ni),
            T_inlet_K=923.15,
        )
    )
    pbr_ni = simulate_pbr(
        ReactorConfig(
            reactor_type='PBR',
            catalyst_name='ni111_tos_lit',
            material_class='SolidCatalyst',
            mechanism_file=str(mech_ni),
            T_inlet_K=923.15,
        )
    )
    fb_ni = simulate_fluidized_bed(
        ReactorConfig(
            reactor_type='Fluidized',
            catalyst_name='ni111_tos_lit',
            material_class='SolidCatalyst',
            mechanism_file=str(mech_ni),
            T_inlet_K=973.15,
            fluidized_mode='circulating',
        )
    )
    for res in (pfr_ni, pbr_ni, fb_ni):
        assert res['off_site_carbon_active'] is True
        assert float(res['c_gamma_to_c_delta_ratio']) > 1.0
        assert float(res['filament_yield_gC_per_gMetal_h']) > 10.0
        assert float(res['encapsulation_lifetime_h']) > 0.0

    # Isolated SAC has no off-site Baker/Helveg filament channel
    mech_sac = write_full_mechanism(
        'sac_no_filament',
        kinetics=CandidateKinetics(
            methane_activation_eV=0.75,
            genome=('SAC', 'Ni', 'N4', 'NG', 'None', 0.0),
            material_class='SAC',
        ),
        output_dir=tmp_path,
    )
    pbr_sac = simulate_pbr(
        ReactorConfig(
            reactor_type='PBR',
            catalyst_name='sac_no_filament',
            material_class='SAC',
            mechanism_file=str(mech_sac),
            T_inlet_K=1100.0,
        )
    )
    assert pbr_sac['off_site_carbon_active'] is False

    # Surface-only regeneration cycling when C_s reaches threshold
    mech_regen = write_full_mechanism(
        'ni_regen_test',
        kinetics=CandidateKinetics(
            methane_activation_eV=0.75,
            genome=ni_genome,
            material_class='SolidCatalyst',
        ),
        off_site_carbon=False,
        output_dir=tmp_path,
    )
    pbr_regen = simulate_pbr(
        ReactorConfig(
            reactor_type='PBR',
            catalyst_name='ni_regen_test',
            material_class='SolidCatalyst',
            mechanism_file=str(mech_regen),
            T_inlet_K=1100.0,
            regen_coverage_threshold=0.10,
            max_regen_cycles=3,
        )
    )
    assert int(pbr_regen['regen_cycles_completed']) >= 1


def test_feedstock_reactor_psa_pemfc_tea_end_to_end_matrix(tmp_path: Path) -> None:
    """Verify end-to-end Feedstock x Reactor x PSA x PEMFC x TEA chain across 4 reactors and 6 feedstocks.

    References:
        - Alves, L. et al. Renew. Sustain. Energy Rev. 2021, 137, 110465 (feedstock & pathway overview).
          https://doi.org/10.1016/j.rser.2020.110465
        - Sánchez-Bastardo, N.; Schlögl, R.; Ruland, H. Ind. Eng. Chem. Res. 2021, 60, 11855-11881.
          https://doi.org/10.1021/acs.iecr.1c01679
        - Parkinson, B. et al. Energy Environ. Sci. 2019, 12, 19-40 (turquoise H2 TEA).
        - Upham, D. C. et al. Science 2017, 358, 917-921 (molten metal CH4 pyrolysis).
          https://doi.org/10.1126/science.aao5023
        - Abdollahi, M. R.; Nathan, G. J.; Jafarian, M. Energies 2024, 17, 290.
          https://doi.org/10.3390/en17020290
    """
    pytest.importorskip('cantera')
    from pipeline.economics.tea import estimate_scenario_range
    from pipeline.fuel_cell.stack import couple_reactor_to_pemfc_stack
    from pipeline.reactors.feedstocks import (
        adapt_reactor_result_to_feedstock,
        resolve_feedstock,
    )
    from pipeline.reactors.mechanisms import CandidateKinetics, write_full_mechanism
    from pipeline.reactors.models import (
        simulate_fluidized_bed,
        simulate_mmbcr,
        simulate_pbr,
        simulate_pfr,
    )
    from pipeline.reactors.reactor_core import ReactorConfig

    mech_hea = write_full_mechanism(
        'hea_e2e',
        kinetics=CandidateKinetics(
            methane_activation_eV=0.75,
            genome=('HEA', ('Fe', 'Co', 'Ni', 'Cr', 'Cu'), 'fcc', '111', 0),
            material_class='HEA',
        ),
        output_dir=tmp_path,
    )
    mech_bini = write_full_mechanism('bini_e2e', E_act_CH4=0.55, output_dir=tmp_path)

    reactor_runs = {
        'PFR': simulate_pfr(
            ReactorConfig(
                reactor_type='PFR',
                catalyst_name='hea_e2e',
                material_class='HEA',
                mechanism_file=str(mech_hea),
                T_inlet_K=1100.0,
            )
        ),
        'PBR': simulate_pbr(
            ReactorConfig(
                reactor_type='PBR',
                catalyst_name='hea_e2e',
                material_class='HEA',
                mechanism_file=str(mech_hea),
                T_inlet_K=1100.0,
            )
        ),
        'Fluidized': simulate_fluidized_bed(
            ReactorConfig(
                reactor_type='Fluidized',
                catalyst_name='hea_e2e',
                material_class='HEA',
                mechanism_file=str(mech_hea),
                T_inlet_K=1100.0,
                fluidized_mode='circulating',
            )
        ),
        'MMBCR': simulate_mmbcr(
            ReactorConfig(
                reactor_type='MMBCR',
                catalyst_name='bini_e2e',
                material_class='MoltenMetal',
                mechanism_file=str(mech_bini),
                T_inlet_K=1273.15,
                catalyst_E_act_eV=0.55,
            )
        ),
    }

    feedstocks = ('CH4', 'C2H6', 'C3H8', 'BIOGAS', 'ASSOC_GAS', 'C10H20_PE')
    for rtype, base_res in reactor_runs.items():
        adapted = {
            fk: adapt_reactor_result_to_feedstock(base_res, resolve_feedstock(fk))
            for fk in feedstocks
        }
        # C3H8 >= C2H6 > CH4 holds across all 4 thermal reactor types
        assert (
            adapted['C3H8']['single_pass_feedstock_conversion']
            >= adapted['C2H6']['single_pass_feedstock_conversion']
            > adapted['CH4']['single_pass_feedstock_conversion']
        ), rtype

        # Biogas carries CO from CO2 co-feed; PSA scrubs CO < 10 ppm for PEMFC stack
        biogas_stack = couple_reactor_to_pemfc_stack(
            adapted['BIOGAS'],
            cathode_catalyst='Spinel_NiCoW',
            orr_overpotential_V=0.16,
            cathode_loading_mg_cm2=0.0,
            psa_co_rejection=0.99985,
            feedstock='biogas',
        )
        assert float(adapted['BIOGAS']['exit_x_CO']) > 0.0, rtype
        assert float(biogas_stack['post_psa_co_ppm']) < float(adapted['BIOGAS']['exit_x_CO']) * 1e6 * 0.001, rtype
        assert float(biogas_stack['stack_net_power_kW']) > 0.0, rtype

        # TEA for CH4 run stays ordered (optimistic < base < conservative) and net < gross
        tea = estimate_scenario_range(
            float(adapted['CH4']['single_pass_CH4_conversion']),
            temperature_K=float(base_res['T_K']),
            solid_c_selectivity=float(adapted['CH4'].get('solid_C_selectivity', 0.95)),
            h2_selectivity=float(adapted['CH4'].get('H2_selectivity', 0.95)),
            compression_delta_p_bar=float(adapted['CH4'].get('ergun_delta_p_bar', 0.5)),
        )
        assert (
            tea['estimates']['optimistic']['h2_cost_usd_kg']
            < tea['estimates']['base']['h2_cost_usd_kg']
            < tea['estimates']['conservative']['h2_cost_usd_kg']
        )
        assert tea['estimates']['base']['h2_cost_usd_kg'] < tea['estimates']['base']['gross_h2_cost_usd_kg']


def test_bio_derived_and_oxygenated_feedstocks_psa_pemfc_tea(tmp_path: Path) -> None:
    """Verify bio-derived & oxygenated feedstocks across PBR/MMBCR, PSA CO scrubbing, PEMFC, and TEA.

    References:
        - Timmerberg, S.; Kaltschmitt, M.; Finkbeiner, M. Energy Convers. Manag. X 2020, 7, 100043
          (carbon-negative biomethane pyrolysis).
        - Palmer, C. et al. Renew. Sustain. Energy Rev. 2021 (direct biogas pyrolysis).
        - Czernik, S.; French, R. Energy Fuels 2006 (catalytic pyrolysis of waste lipids to H2).
        - Valliyappan, T.; Bakhshi, N. N.; Dalai, A. K. Int. J. Hydrogen Energy 2008 (glycerol pyrolysis).
        - Wang, D. et al. Ind. Eng. Chem. Res. 1997 (catalytic cracking of bio-oil to H2 + biochar).
        - Chen, W.-H. et al. Prog. Energy Combust. Sci. 2021 (biomass catalytic pyrolysis).
        - Sánchez-Bastardo, N.; Schlögl, R.; Ruland, H. Ind. Eng. Chem. Res. 2021, 60, 11855-11881.
          https://doi.org/10.1021/acs.iecr.1c01679
    """
    pytest.importorskip('cantera')
    from pipeline.economics.tea import estimate_scenario_range
    from pipeline.fuel_cell.stack import couple_reactor_to_pemfc_stack
    from pipeline.reactors.feedstocks import (
        adapt_reactor_result_to_feedstock,
        resolve_feedstock,
    )
    from pipeline.reactors.mechanisms import CandidateKinetics, write_full_mechanism
    from pipeline.reactors.models import simulate_mmbcr, simulate_pbr
    from pipeline.reactors.reactor_core import ReactorConfig

    mech_hea = write_full_mechanism(
        'hea_bio',
        kinetics=CandidateKinetics(
            methane_activation_eV=0.75,
            genome=('HEA', ('Fe', 'Co', 'Ni', 'Cr', 'Cu'), 'fcc', '111', 0),
            material_class='HEA',
        ),
        output_dir=tmp_path,
    )
    mech_bini = write_full_mechanism('bini_bio', E_act_CH4=0.55, output_dir=tmp_path)

    pbr_base = simulate_pbr(
        ReactorConfig(
            reactor_type='PBR',
            catalyst_name='hea_bio',
            material_class='HEA',
            mechanism_file=str(mech_hea),
            T_inlet_K=1100.0,
        )
    )
    mmbcr_base = simulate_mmbcr(
        ReactorConfig(
            reactor_type='MMBCR',
            catalyst_name='bini_bio',
            material_class='MoltenMetal',
            mechanism_file=str(mech_bini),
            T_inlet_K=1273.15,
            catalyst_E_act_eV=0.55,
        )
    )

    bio_feeds = (
        'BIOMETHANE',
        'C18H34O2_LIPID',
        'C3H8O3_GLYCEROL',
        'C6H10O2_BIOOIL',
        'C6H10O4_BIOMASS',
    )
    for rtype, base_res in (('PBR', pbr_base), ('MMBCR', mmbcr_base)):
        adapted = {
            fk: adapt_reactor_result_to_feedstock(base_res, resolve_feedstock(fk))
            for fk in bio_feeds
        }
        # Biomethane has n_O=0 -> zero CO and >90% solid carbon selectivity
        assert float(adapted['BIOMETHANE']['exit_x_CO']) == pytest.approx(0.0, abs=1e-9), rtype
        assert float(adapted['BIOMETHANE']['solid_C_selectivity']) > 0.90, rtype

        # Oxygenated bio-feedstocks crack more readily than CH4/biomethane and co-produce CO
        for ox_fk in ('C18H34O2_LIPID', 'C3H8O3_GLYCEROL', 'C6H10O2_BIOOIL', 'C6H10O4_BIOMASS'):
            assert (
                float(adapted[ox_fk]['single_pass_feedstock_conversion'])
                > float(adapted['BIOMETHANE']['single_pass_feedstock_conversion'])
            ), (rtype, ox_fk)
            assert float(adapted[ox_fk]['exit_x_CO']) > 0.0, (rtype, ox_fk)
            assert (
                float(adapted[ox_fk]['solid_C_selectivity'])
                < float(adapted['BIOMETHANE']['solid_C_selectivity'])
            ), (rtype, ox_fk)

        # Higher O/C ratio (C6H10O4_BIOMASS vs C18H34O2_LIPID) produces more CO in the gas phase
        assert (
            float(adapted['C6H10O4_BIOMASS']['exit_x_CO'])
            > float(adapted['C18H34O2_LIPID']['exit_x_CO'])
        ), rtype

        # PSA CO scrubbing preserves PEMFC stack power on oxygenated bio-oil/biomass feeds
        for ox_fk in ('C3H8O3_GLYCEROL', 'C6H10O2_BIOOIL', 'C6H10O4_BIOMASS'):
            clean = couple_reactor_to_pemfc_stack(
                adapted[ox_fk],
                cathode_catalyst='Spinel_NiCoW',
                orr_overpotential_V=0.16,
                cathode_loading_mg_cm2=0.0,
                psa_co_rejection=0.99985,
                feedstock=ox_fk,
            )
            poor = couple_reactor_to_pemfc_stack(
                adapted[ox_fk],
                cathode_catalyst='Spinel_NiCoW',
                orr_overpotential_V=0.16,
                cathode_loading_mg_cm2=0.0,
                psa_co_rejection=0.90,
                feedstock=ox_fk,
            )
            assert float(clean['post_psa_co_ppm']) < float(poor['post_psa_co_ppm']), (rtype, ox_fk)
            assert float(clean['stack_net_power_kW']) > float(poor['stack_net_power_kW']), (rtype, ox_fk)

        # TEA: both Biomethane and Biomass retain positive solid-C credits and ordered cost bands
        tea_rng = estimate_scenario_range(
            float(adapted['BIOMETHANE']['single_pass_feedstock_conversion']),
            temperature_K=float(base_res['T_K']),
            solid_c_selectivity=float(adapted['BIOMETHANE']['solid_C_selectivity']),
            h2_selectivity=float(adapted['BIOMETHANE']['H2_selectivity']),
        )
        tea_bio = estimate_scenario_range(
            float(adapted['C6H10O4_BIOMASS']['single_pass_feedstock_conversion']),
            temperature_K=float(base_res['T_K']),
            solid_c_selectivity=float(adapted['C6H10O4_BIOMASS']['solid_C_selectivity']),
            h2_selectivity=float(adapted['C6H10O4_BIOMASS']['H2_selectivity']),
        )
        for tea in (tea_rng, tea_bio):
            assert (
                tea['estimates']['optimistic']['h2_cost_usd_kg']
                < tea['estimates']['base']['h2_cost_usd_kg']
                < tea['estimates']['conservative']['h2_cost_usd_kg']
            )
            assert (
                tea['estimates']['base']['h2_cost_usd_kg']
                < tea['estimates']['base']['gross_h2_cost_usd_kg']
            ), rtype


def test_screening_and_descriptor_parity_benchmarks() -> None:
    """Verify interfacial pyrolysis descriptor AUC, quantum reference parity, and ORR volcano ranking.

    References:
        - Upham, D. C. et al. Science 2017, 358, 917-921 (molten Ni-Bi CH4 pyrolysis).
          https://doi.org/10.1126/science.aao5023
        - Palmer, C. et al. ACS Catal. 2019, 9, 8337-8345 (Cu-Bi molten alloy catalysis).
          https://doi.org/10.1021/acscatal.9b01833
        - Bengaard, H. S. et al. J. Catal. 2002, 209, 365-384 (Ni(111) CH4 TS barrier).
          https://doi.org/10.1006/jcat.2002.3579
        - Nørskov, J. K. et al. J. Phys. Chem. B 2004, 108, 17886-17892 (ORR volcano).
    """
    import json
    import pandas as pd

    from pipeline.evidence.pyrolysis_benchmark import (
        analyze_interfacial_pyrolysis_benchmark,
        validate_benchmark,
    )
    from pipeline.evidence.volcano_crosscheck import rank_descriptors, volcano_rate_log10

    repo_root = Path(__file__).resolve().parent.parent
    benchmark_path = repo_root / 'docs/evidence/pyrolysis_benchmark_dataset.json'
    screening_csv = repo_root / 'results/screening/pyrolysis_benchmark.csv'
    quantum_manifest_path = repo_root / 'tests/fixtures/quantum_reference_manifest.json'

    benchmark = json.loads(benchmark_path.read_text(encoding='utf-8'))
    assert validate_benchmark(benchmark) == []

    rows = pd.read_csv(screening_csv).to_dict(orient='records')
    report = analyze_interfacial_pyrolysis_benchmark(benchmark, rows)
    assert report['conditions_scored'] == 24
    assert report['acceptance_passed'] is True
    assert float(report['interfacial_carbon_displacement']['auc']) >= 0.95
    assert float(report['interfacial_pyrolysis_score']['auc']) >= 0.90
    assert float(report['interfacial_pyrolysis_score']['ci95_low']) > 0.80
    assert float(report['auc_improvement']) >= 0.35

    # Quantum reference manifest integrity (Bengaard et al. 2002 Ni(111) CH4 activation anchor)
    manifest = json.loads(quantum_manifest_path.read_text(encoding='utf-8'))
    assert manifest['references']
    assert any(
        '10.1006/jcat.2002.3579' in str(item.get('source_url', ''))
        and abs(float(item.get('value', 0.0)) - 1.05) < 1e-6
        for item in manifest['references']
    )

    # ORR volcano descriptor ranking peaks near dG_OH = 0.86 eV
    assert volcano_rate_log10(0.86) > volcano_rate_log10(0.45)
    assert volcano_rate_log10(0.86) > volcano_rate_log10(1.25)
    ranked = rank_descriptors(
        [
            {'candidate_id': 'weak', 'dG_OH_eV': 1.25},
            {'candidate_id': 'opt', 'dG_OH_eV': 0.86},
            {'candidate_id': 'strong', 'dG_OH_eV': 0.45},
        ]
    )
    assert ranked[0]['candidate_id'] == 'opt'
