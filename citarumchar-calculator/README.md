# CITARUMCHAR — Biochar Dye-Filter Screening Calculator

![License: MIT](https://img.shields.io/badge/license-MIT-1D7B6F) ![Offline ready](https://img.shields.io/badge/offline-ready-1D7B6F) ![GIC 2026](https://img.shields.io/badge/GIC-2026-535E5B)

Pre-investment sizing and cost screening of Karawang rice-husk biochar dye filters against single-pass commercial activated carbon (CAC).

**Live calculator:** https://<username>.github.io/citarumchar-calculator/

## Quick start

Open `index.html` in any browser. No build step, server or internet connection is needed.

```bash
pip install -r pipeline/requirements.txt
python pipeline/giva_pipeline.py selftest
python pipeline/giva_pipeline.py cost --config cost_config.json --out results   # fill in from pipeline/cost_config_template.json
```

## Model

| Quantity | Equation |
|---|---|
| Effective cycles | `N_eff = Σ r^(k−1), k = 1..N` |
| Media demand (kg/m³) | `m_ads = max(0, C0 − Ct) / (η_bed · q · N_eff)` |
| Media cost (IDR/kg) | `U_bio = P_husk/Y_char + E_spec·P_elec + C_chem + C_capex + C_trans` |
| Regeneration (IDR/kg) | `C_regen = (N − 1) · 1500` |
| Treatment cost (IDR/m³) | `C_treat = m_ads · (U_bio + C_regen + C_disp)` |
| CAC baseline (IDR/m³) | `C_CAC = max(0, C0 − Ct)/(η_bed · q_CAC) · (25000 + C_disp)` |
| Ceiling media cost (IDR/kg) | `U_bio,max = C_CAC/m_ads − C_regen − C_disp` |

300 operating days per year. SDG figures are for a 20-SME cluster.

## Limits of the evidence

- Capacities (`q`) are published batch values. Some are fitted maxima (q_max), which a real bed will not necessarily reach.
- Bed efficiency, cycle retention, regeneration cost, CapEx and husk price are assumptions awaiting pilot data and local quotes.
- 5 of the 156 records are flagged by a mass-balance check, four of them from the anionic study by Loc et al. (2022).
- Machine learning is not used for capacities: leave-one-paper-out R² was at most 0.12 for the unified models.
- CAC capacity (150 / 173.3 mg/g) is a cationic benchmark and is also applied to anionic cases.

## Disclaimer

Screening tool only. Before capital deployment, fixed-bed pilot column testing must verify compliance with Permen LH/BPLH No. 12/2025 for textile wastewater (color ≤ 200 Pt-Co; COD ≤ 150 mg/L below 100 m³/d) and TCLP leaching of spent media. Removing dye mass does not by itself show that color or COD limits are met.
