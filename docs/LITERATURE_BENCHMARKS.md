# Literature Alignment Summary

This document summarizes how the pipeline's physics, electrochemistry, fuel-cell, and techno-economic models compare against established literature benchmarks. All values below are verified by automated contract tests on RunPod (`tests/test_literature_alignment.py`, `tests/test_reactor_reference_integration.py`, `tests/test_volcano_crosscheck.py`).

## 1. Methane Pyrolysis Thermodynamics & Kinetics

| Benchmark | Literature Reference | Literature Value / Trend | Pipeline Result |
| :--- | :--- | :--- | :--- |
| $\text{CH}_4 \rightleftharpoons \text{C(gr)} + 2\text{ H}_2$ ($1\text{ bar}$) | Muradov (2005) / NIST | $X_\text{eq} = 0.385$ (`773 K`), `0.842` (`1000 K`), `0.993` (`1400 K`) | Exact match (`diff = 0.000000` across `773–1400 K`) |
| $\text{Ni}(111)/\text{SiO}_2$ PFR ($\tau = 4.0\text{ s}$) | Bengaard et al. (2002) / Alves et al. (2021) | `14.56%` (`923 K`), `26.33%` (`973 K`) | `14.56%` (`923 K`), `26.34%` (`973 K`) |
| $\text{Ni–Fe–Co}$ HEA Filament PBR (`3 bar`, `1100 K`) | Endothermic pyrolysis ($\Delta H^\circ_{298} = +74.85\text{ kJ/mol}$) | Adiabatic bed quenches without wall heating | Isothermal: `85.04%` (`1100 K`) vs. Adiabatic: `25.61%` ($T_\text{exit} = 809.1\text{ K}$) |
| $\text{Bi–Ni}$ MMBCR (`1273 K`, $E_\text{act} = 0.55\text{ eV}$) | Upham et al., *Science* 2017 | $\text{H}_2$ selectivity `97–99%`, minor $\text{C}_2$s | $X = 30.77\%$, $\text{H}_2$ sel `97.61%`, $\text{C}_2$ sel `4.66%` |
| Multi-feedstock reactivity (`1100 K`) | Weaker C–C / secondary C–H bonds | $\text{C}_3\text{H}_8 \ge \text{C}_2\text{H}_6 > \text{CH}_4$ | `PBR`: $\text{C}_3\text{H}_8$ (`99.9%`) $\ge$ $\text{C}_2\text{H}_6$ (`99.9%`) $>$ $\text{CH}_4$ (`93.2%`) |

## 2. Electrochemistry, PEMFC, & ORR Volcano

| Benchmark | Literature Reference | Literature Value / Trend | Pipeline Result |
| :--- | :--- | :--- | :--- |
| ORR Volcano ($\Delta G_{\text{OH}^*}$) | Nørskov et al., *J. Phys. Chem. B* 2004 | Peak near $\Delta G_{\text{OH}^*} \approx 0.86\text{ eV}$ | $\log_{10}(\text{rate}) = 0.000$ at `0.86 eV`; symmetric drop on strong/weak legs |
| PEMFC $\text{Pt/C}$ (`353 K`, Nafion-212) | DOE Fuel Cell Benchmarks | $\text{OCV} \approx 1.05\text{–}1.2\text{ V}$; `0.5–0.7 W/cm²` at `0.6 V` | $\text{OCV}_\text{wet} = 1.171\text{ V}$; `0.550 W/cm²` at `0.6 V`; peak `1.076 W/cm²` |
| Coupled `Spinel_NiCoW` PEMFC Stack (`400` cells) | PGM-free / low-PGM high-activity cathodes | Outperforms $\text{Pt/C}$ when $\eta_\text{ORR} < 0.20\text{ V}$ | Peak `2.415 W/cm²` ($\eta_\text{peak} = 48.2\%$); `272.7 kW` net (`$29/kW`) |
| Molten Electrochemical Equilibrium | Butler–Volmer reversible limit | $j = 0$ at $\eta_a = 0$ | $j = 0.000000\text{ A/cm}^2$, $X = 0.0000$ at $V_\text{eq} = 0.02\text{ V}$ |

## 3. Techno-Economic Analysis (TEA) & Catalyst Phase Gating

* **$\text{CH}_4$ Pyrolysis LCOH (`X = 0.90`, `1273 K`, $s_{\text{H}_2} = 0.985$, $\Delta P = 0.5\text{ bar}$):** Base gross cost is `\$1.851/kg H₂` (`\$1.075/kg` net after solid-carbon credit; `9.83 kWh/kg H₂`), aligning with Parkinson et al. (*Energy Environ. Sci.* 2019) and DOE turquoise $\text{H}_2$ ranges (`\$1.2–2.2/kg` gross, `< \$1.2/kg` net).
* **High-$T$ Phase-Stability Gating (`1100 K` pyrolysis):** `HEA`, `SAC`, `DAC`, `SAA`, `MAXPhase`, and `Spinel` pass structural and thermodynamic admissibility, whereas `MXene` (surface termination loss to $\text{TiC}$), `Perovskite` (reductive metal exsolution), volatile-halide `SupportedNanoparticle` (`Br`), and volatile `Te` `MoltenMetal` are automatically gated out-of-scope.
