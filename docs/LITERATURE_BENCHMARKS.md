# Literature Alignment Summary

Concise comparison of pipeline outputs against peer-reviewed literature. Automated checks live in [test_literature_alignment.py](file:///Users/ilhanraja/Downloads/Files/Data/Files/Code/hydrogen/tests/test_literature_alignment.py), [test_reactor_reference_integration.py](file:///Users/ilhanraja/Downloads/Files/Data/Files/Code/hydrogen/tests/test_reactor_reference_integration.py), and [test_volcano_crosscheck.py](file:///Users/ilhanraja/Downloads/Files/Data/Files/Code/hydrogen/tests/test_volcano_crosscheck.py).

## 1. Methane Pyrolysis Thermodynamics & Reactors

| Benchmark | Literature Value / Trend | Pipeline Result | Source |
| :--- | :--- | :--- | :--- |
| $\text{CH}_4 \rightleftharpoons \text{C(gr)} + 2\text{ H}_2$ ($1\text{ bar}$) | $X_\text{eq} = 0.385$ (`773 K`), `0.842` (`1000 K`), `0.993` (`1400 K`) | Exact match (`diff = 0.000000`) across `773–1400 K` | [Sánchez-Bastardo et al. (2021)](https://doi.org/10.1021/acs.iecr.1c01679), [NIST](https://webbook.nist.gov/cgi/cbook.cgi?ID=C1333740&Mask=1) |
| $\text{Ni}(111)/\text{SiO}_2$ PFR ($\tau = 4.0\text{ s}$) | `14.56%` (`923 K`), `26.33%` (`973 K`) | `14.56%` (`923 K`), `26.34%` (`973 K`) | [Bengaard et al. (2002)](https://doi.org/10.1006/jcat.2002.3579), [Alves et al. (2021)](https://doi.org/10.1016/j.rser.2020.110465) |
| $\text{Ni–Fe–Co}$ HEA PBR (`3 bar`, `1100 K`) | Endothermic quench without wall heating ($\Delta H^\circ_{298} = +74.85\text{ kJ/mol}$) | Isothermal `85.04%` vs. Adiabatic `25.61%` ($T_\text{exit} = 809.1\text{ K}$) | [Gili et al. (2019)](https://doi.org/10.1021/acscatal.9b00733), [Xu et al. (2021)](https://doi.org/10.1016/j.apcata.2020.117967) |
| Circulating Fluidized Bed (`1100 K`) | Continuous carbon outfeed sustains activity vs. batch | `32.69%` (Kunii–Levenspiel `64.33%`) | [Ermakova & Ermakov (2002)](https://doi.org/10.1016/S0920-5861(02)00248-1), [Takenaka et al. (2001)](https://doi.org/10.1016/S0926-860X(01)00593-2) |
| $\text{Bi–Ni}$ MMBCR (`1273 K`, $E_\text{act} = 0.55\text{ eV}$) | $\text{H}_2$ selectivity `97–99%`, minor $\text{C}_2$s | $X = 30.77\%$, $\text{H}_2$ sel `97.61%`, $\text{C}_2$ sel `4.66%` | [Upham et al. (2017)](https://doi.org/10.1126/science.aao5023), [Palmer et al. (2019)](https://doi.org/10.1021/acscatal.9b01833), [Chen et al. (2023)](https://doi.org/10.1126/science.adh8872) |
| Multi-feedstock reactivity (`1100 K`) | Weaker C–C / secondary C–H bonds: $\text{C}_3\text{H}_8 \ge \text{C}_2\text{H}_6 > \text{CH}_4$ | `PBR`: $\text{C}_3\text{H}_8$ (`99.9%`) $\ge \text{C}_2\text{H}_6$ (`99.9%`) $> \text{CH}_4$ (`93.2%`) | [Alves et al. (2021)](https://doi.org/10.1016/j.rser.2020.110465) |

## 2. Electrochemistry, PEMFC, & ORR Volcano

| Benchmark | Literature Value / Trend | Pipeline Result | Source |
| :--- | :--- | :--- | :--- |
| ORR Volcano ($\Delta G_{\text{OH}^*}$) | Peak near $\Delta G_{\text{OH}^*} \approx 0.86\text{ eV}$ | $\log_{10}(\text{rate}) = 0.000$ at `0.86 eV`; symmetric strong/weak legs | Nørskov et al. (*J. Phys. Chem. B* 2004) |
| PEMFC $\text{Pt/C}$ (`353 K`, Nafion-212) | $\text{OCV} \approx 1.05\text{–}1.2\text{ V}$; `0.5–0.7 W/cm²` at `0.6 V` | $\text{OCV}_\text{wet} = 1.171\text{ V}$; `0.550 W/cm²` at `0.6 V`; peak `1.076 W/cm²` | [Jiao et al. (2021)](https://doi.org/10.1038/s41578-021-00291-y), Springer et al. (1991) |
| `Spinel_NiCoW` Stack (`400` cells) | Outperforms $\text{Pt/C}$ at $\eta_\text{ORR} < 0.20\text{ V}$ | Peak `2.415 W/cm²` ($\eta_\text{peak} = 48.2\%$); `272.7 kW` net (`$29/kW`) | [Proietti et al. (2011)](https://doi.org/10.1126/science.1200832) |
| Molten Electrochemical Equilibrium | $j = 0$ at $\eta_a = 0$ (Butler–Volmer) | $j = 0.000000\text{ A/cm}^2$, $X = 0.0000$ at $V_\text{eq} = 0.02\text{ V}$ | Butler–Volmer kinetics |

## 3. Techno-Economic Analysis (TEA) & Catalyst Phase Gating

* **$\text{CH}_4$ Pyrolysis LCOH (`X = 0.90`, `1273 K`, $s_{\text{H}_2} = 0.985$, $\Delta P = 0.5\text{ bar}$):** Base gross cost is `\$1.851/kg H₂` (`\$1.075/kg` net after solid-carbon credit; `9.83 kWh/kg H₂`), matching Parkinson et al. (*Energy Environ. Sci.* 2019) and [Sánchez-Bastardo et al. (2021)](https://doi.org/10.1021/acs.iecr.1c01679) (`\$1.2–2.2/kg` gross, `< \$1.2/kg` net).
* **High-$T$ Phase-Stability Gating (`1100 K`):** `HEA`, `SAC` ([Akri et al., 2019](https://doi.org/10.1038/s41467-019-12843-w)), `DAC`, `SAA` ([Greeley & Mavrikakis, 2005](https://doi.org/10.1021/jp046540q)), `MAXPhase`, and `Spinel` pass; `MXene`, `Perovskite`, volatile-halide `SupportedNanoparticle`, and `Te` `MoltenMetal` ([Scheiblehner et al., 2023](https://doi.org/10.3390/met13071310)) are gated out-of-scope.

## 4. Catalyst Category $\times$ Reactor Type Matrix

| Catalyst Category | `PFR` / `PBR` / `Fluidized` (`773–1300 K`) | `MMBCR` (`1273 K`) | `NTEC` (`423–473 K`) & `Electrochemical` (`353 / 823 K`) | PEMFC Cathode (`353 K`) | Key Literature Basis |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `SolidCatalyst`, `SupportedNanoparticle` | In-scope; Baker/Helveg $C_\gamma/C_\delta$ filament growth ($\eta_\text{site}=1.0$) | Excluded (solid) | In-scope | `SolidCatalyst` in-scope | [Baker et al. (1972)](https://doi.org/10.1016/0021-9517(72)90032-2), [Helveg et al. (2004)](https://doi.org/10.1038/nature02278), [Xu et al. (2021)](https://doi.org/10.1016/j.apcata.2020.117967) |
| `HEA`, `SAA` | In-scope; off-site carbon gated to Ni/Fe/Co hosts ($\eta_\text{site}=1.0$) | Excluded (solid) | In-scope | In-scope | [Gili et al. (2019)](https://doi.org/10.1021/acscatal.9b00733), [Greeley & Mavrikakis (2005)](https://doi.org/10.1021/jp046540q) |
| `SAC`, `DAC` | In-scope; surface-only (no filament/carbide diffusion, $\eta_\text{site}=0.06\text{–}0.10$) | Excluded (solid) | In-scope | In-scope | [Akri et al. (2019)](https://doi.org/10.1038/s41467-019-12843-w) |
| `MAXPhase`, `Spinel`, `MetalFreeCarbon` | In-scope; surface-only ($\eta_\text{site}=0.03\text{–}0.25$) | Excluded (solid) | In-scope | In-scope | [Proietti et al. (2011)](https://doi.org/10.1126/science.1200832), [Sánchez-Bastardo et al. (2021)](https://doi.org/10.1021/acs.iecr.1c01679) |
| `MoltenMetal` | Excluded (liquid bed) | In-scope (`NiMo-Bi > Bi-Ni > Cu-Bi > Sn`; `Te` gated) | In-scope | Out-of-scope (liquid) | [Upham et al. (2017)](https://doi.org/10.1126/science.aao5023), [Palmer et al. (2019)](https://doi.org/10.1021/acscatal.9b01833), [Chen et al. (2023)](https://doi.org/10.1126/science.adh8872), [Le et al. (2024)](https://doi.org/10.1002/aic.18540) |
| `MOF`, `COF`, `MXene`, `Perovskite` | Out-of-scope at $\ge 700\text{ K}$ (pyrolyze/carburize/exsolve; ADR 0001) | Excluded (solid) | In-scope (low-$T$ NTEC / aqueous EC) | In-scope (`353 K`) | [Hupp & Farha et al. (2022)](https://doi.org/10.1039/d2ee01010k) |
| `MetalHydride` | Out-of-scope ($P_{\text{H}_2}\approx 0$ unloads & carburizes; ADR 0001) | Excluded (solid) | In-scope (screening) | Out-of-scope | [Joubert et al. (2021)](https://doi.org/10.1016/j.jallcom.2020.158163), [El-Eskandarany et al. (2020)](https://doi.org/10.3390/app10134618) |

## 5. PEMFC Cathode Matrix, TOS Deactivation, & Feedstock-to-TEA

* **12 Admissible PEMFC Cathode Classes:** `Spinel`, `SAC`, `DAC`, `HEA`, `SAA`, `SolidCatalyst`, `Perovskite`, `MXene`, `MAXPhase`, `MOF`, `COF`, and `MetalFreeCarbon` all pass `pemfc_cathode_scope` at `353.15 K`, preserve `OCV_wet_V` (`1.05–1.22 V`), and rank monotonically with CHE ORR overpotential ([Proietti et al., 2011](https://doi.org/10.1126/science.1200832); [Jiao et al., 2021](https://doi.org/10.1038/s41578-021-00291-y)).
* **TOS Filament vs. Encapsulation & Regeneration:** `Ni(111)/SiO₂` matches the `8–10 gC/(gNi·h)` filament yield and `4–50 h` TOS lifetime bands ([Snoeck et al., 1997](https://doi.org/10.1006/jcat.1997.1634); [Takenaka et al., 2001](https://doi.org/10.1016/S0926-860X(01)00593-2); [Amin et al., 2011](https://doi.org/10.1021/ie201194z)), while `SAC` disables off-site filament diffusion ([Akri et al., 2019](https://doi.org/10.1038/s41467-019-12843-w)) and `PBR` regeneration cycling restores surface sites when `C_s` reaches threshold.
* **Feedstock $\times$ Reactor $\times$ PSA $\times$ PEMFC $\times$ TEA:** Across `PFR`, `PBR`, `Fluidized`, and `MMBCR`, `C₃H₈ >= C₂H₆ > CH₄` holds universally, PSA (`0.99985` CO rejection) scrubs `BIOGAS` CO below `10 ppm` for stack power generation, and TEA maintains `optimistic < base < conservative` and `net < gross` LCOH ([Sánchez-Bastardo et al., 2021](https://doi.org/10.1021/acs.iecr.1c01679); [Abdollahi et al., 2024](https://doi.org/10.3390/en17020290)).
* **Bio-Derived & Oxygenated Feedstocks:** Across `PBR` and `MMBCR`, `BIOMETHANE` (`n_O = 0`) preserves `exit_x_CO = 0` and `> 90%` solid-carbon selectivity, while oxygenated bio-feeds (`C18H34O2_LIPID`, `C3H8O3_GLYCEROL`, `C6H10O2_BIOOIL`, `C6H10O4_BIOMASS`) crack at lower BEP barriers, partition oxygen into `CO` monotonically with O/C ratio (`C6H10O4_BIOMASS > C18H34O2_LIPID`), rely on PSA CO scrubbing for PEMFC stack power, and trade off solid-carbon co-product credit in TEA (Timmerberg et al., 2020; Czernik & French, 2006; Valliyappan et al., 2008; Wang et al., 1997; Chen et al., 2021).
