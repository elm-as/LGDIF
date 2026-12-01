<div align="center">

# LGDIF - Loss Given Default & IFRS 9 Recovery Intelligence
### Zero-One Inflated Beta (ZOIB), Two-Stage Hurdle, Downturn LGD & Expected Credit Loss

<br/>

![Kaggle](https://img.shields.io/badge/Dataset-LendingClub%20Defaulted%20Loans-0F2942?style=flat-square&logo=kaggle&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![IFRS9](https://img.shields.io/badge/Standard-IFRS%209%20%2F%20Basel%20III-0F766E?style=flat-square)
![ZOIB](https://img.shields.io/badge/ZOIB%20MAE-0.0649%20(Best)-0F766E?style=flat-square)
![Stress](https://img.shields.io/badge/Severe%20ECL%20Shock-+77.0%25-B91C1C?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

**An institutional credit-risk system modeling post-default Loss Given Default (LGD) on $[0, 1]$, bimodal boundary masses, Basel III Frye-Jacobs Downturn LGD stress-testing, and IFRS 9 ECL provisioning with zero post-default leakage.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>5,627</h2><sub>real defaulted loans (2007–2011)</sub></td>
<td align="center"><h2>34.71%</h2><sub>total-loss boundary spike (LGD = 1)</sub></td>
<td align="center"><h2>0.0649</h2><sub>ZOIB OOT MAE (lowest)</sub></td>
<td align="center"><h2>0.0507</h2><sub>best OOT CRPS</sub></td>
<td align="center"><h2>+76.96%</h2><sub>IFRS 9 ECL severe shock</sub></td>
<td align="center"><h2>+182.7%</h2><sub>Top-20% collection lift vs random</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Banking Credit-Risk Problem & Zero-Leakage Guard](#banking-credit-risk-problem--zero-leakage-guard)
2. [System Architecture](#system-architecture)
3. [Variable Dictionary & Hyperparameters](#variable-dictionary--hyperparameters)
4. [Out-of-Time Bimodal Calibration Benchmark](#out-of-time-bimodal-calibration-benchmark)
5. [IFRS 9 / Basel III Downturn LGD & Recovery Prioritization](#ifrs-9--basel-iii-downturn-lgd--recovery-prioritization)
6. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
7. [Quickstart & Reproduction](#quickstart--reproduction)
8. [Scientific Conclusion](#scientific-conclusion)

---

## Banking Credit-Risk Problem & Zero-Leakage Guard

Once a borrower enters default (`Charged Off`), the bank must estimate **Loss Given Default (LGD)**:
$$\text{LGD} = \text{clip}\left(1 - \frac{\text{recoveries} - \text{collection\_recovery\_fee}}{\text{EAD}},\, 0,\, 1\right), \quad \text{EAD} = \max(\text{funded\_amnt} - \text{total\_rec\_prncp},\, 1)$$

Unlike binary Probability of Default (PD), LGD is bounded on $[0, 1]$ with strong **boundary inflation** (`34.71%` complete loss at $\text{LGD}=1$, `0.30%` full cure at $\text{LGD}=0$, `64.99%` interior recovery). Naive regressions fail boundary probability mass calibration and frequently leak post-default payment columns (`total_pymnt`, `recoveries`, `last_pymnt_amnt`). `LGDIF` enforces:
1. **Strict Post-Default Column Purge**: All 14 post-origination/repayment columns are blacklisted and audited automatically in `tests/`.
2. **Chronological Out-of-Time Split**: Trained strictly on `2007–2010` (`2,371` defaults spanning the 2008–2009 GFC) and evaluated on `2011` (`3,256` defaults, `$28.19M` EAD).

---

## System Architecture

```mermaid
flowchart LR
    A["LendingClub CSV (39,717 Loans)"] --> B["Charged-Off Filter & Basel III EAD/LGD"]
    B --> C["Leak-Free Origination Features & OOT Split"]
    C --> D["4-Model Suite: OLS, LightGBM, Two-Stage Hurdle, ZOIB"]
    D --> E["Bimodal Calibration (CRPS, Pinball, 1-Wasserstein)"]
    D --> F["IFRS 9 Frye-Jacobs Downturn ECL & Recovery Lift"]
    E --> G["300 DPI PNGs & Plotly Dashboard"]
    F --> G

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style C fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style D fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style F fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
    style G fill:#E0F2FE,stroke:#0F2942,color:#0F172A
```

---

## Variable Dictionary & Hyperparameters

| Feature | Type | Credit-Risk Meaning |
|---|---|---|
| `log_funded_amnt`, `term_months`, `int_rate_pct` | Contract | Exposure size, amortization horizon (36 vs 60m), risk-priced coupon |
| `grade_num` (`A=1..G=7`) | Underwriting | Origination risk grade mapped to Basel TTC PD |
| `log_annual_inc`, `dti_ratio`, `loan_to_income`, `installment_to_income` | Affordability | Borrower repayment capacity and leverage at origination |
| `delinq_2yrs`, `inq_last_6mths`, `open_acc`, `pub_rec`, `revol_util_pct` | Bureau | Pre-default credit bureau stress indicators |
| `unrate_orig_pct` | Macro | Annual US unemployment rate at origination year (FRED UNRATE) |
| `home_mortgage`, `home_own`, `income_verified`, `purpose_*` | Structural | Collateral proxy, income verification, and loan purpose |

| Hyperparameter | Value | Purpose |
|---|---|---|
| `oot_split_year` | `2011` | Chronological out-of-time evaluation cutoff (`2007–2010` train vs `2011` test) |
| `zero_eps` / `one_eps` | `0.01` / `0.99` | Boundary thresholds defining ZOIB point masses at `0` and `1` |
| `beta_precision_floor` / `cap` | `2.0` / `60.0` | Bounded MLE search interval for Beta precision $\phi$ |
| `n_mc_crps` | `250` | Deterministic Monte Carlo draws per loan for exact mixture CRPS |
| `vasicek_rho` | `0.15` | Basel III asset correlation for Frye-Jacobs Downturn LGD stress |
| `collection_cost_usd` | `$150.00` | Agency collection cost per worked account in recovery prioritization |

---

## Out-of-Time Bimodal Calibration Benchmark

| Model | OOT RMSE | OOT MAE | CRPS | Pinball q10 | Pinball q50 | 1-Wasserstein | Pred `P(LGD=1)` | Obs `P(LGD=1)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clipped OLS Baseline** | **0.1214** | 0.0725 | **0.0507** | 0.0302 | **0.0363** | **0.0208** | 0.06% | 31.79% |
| **Single-Stage LightGBM** | 0.1240 | 0.0747 | 0.0545 | 0.0281 | 0.0373 | 0.0218 | 0.49% | 31.79% |
| **Two-Stage Hurdle (LGBM + Beta)** | 0.1243 | 0.0745 | 0.0535 | 0.0282 | 0.0366 | 0.0254 | 41.55% | 31.79% |
| **Zero-One Inflated Beta (ZOIB)** | 0.1237 | **0.0649** | 0.0527 | **0.0262** | 0.0371 | 0.0277 | **39.99%** | 31.79% |

---

## IFRS 9 / Basel III Downturn LGD & Recovery Prioritization

| Macro Stress Scenario | UNRATE Shock | Mean Portfolio LGD | Downturn LGD Uplift | Portfolio ECL ($M) | ECL Delta vs Base |
|---|---:|---:|---:|---:|---:|
| **Baseline (TTC)** | `0 bps` | `92.02%` | `+0.00%` | `$5.45M` | `+0.00%` |
| **Mild Slowdown** | `+100 bps` | `96.36%` | `+4.34%` | `$6.26M` | `+14.85%` |
| **Adverse** | `+200 bps` | `98.15%` | `+6.13%` | `$7.62M` | `+39.74%` |
| **Severe Recession** | `+450 bps` | `99.37%` | `+7.34%` | `$9.65M` | **+76.96%** |

- **Collection Desk Prioritization (Top 20% Capacity)**: Targeting accounts by expected net recovery yields **`$969,694`** realized net recovery vs **`$342,999`** under random allocation (**`+182.71%` lift**), with `85.60%` of defaulted accounts estimated net-profitable after `$150` collection cost.

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard**: [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/lgdif_bimodal_lgd_ifrs9_study.ipynb`](notebooks/lgdif_bimodal_lgd_ifrs9_study.ipynb)

<div align="center">
  <img src="images/lgdif_bimodal_distribution.png" alt="Bimodal LGD Distribution and QQ Calibration" width="95%"/>
  <br/>
  <sub>Figure 1: Observed OOT LGD density vs ZOIB/OLS predictive distributions and marginal QQ calibration on [0, 1].</sub>
</div>
<br/>
<div align="center">
  <img src="images/lgdif_calibration_benchmark.png" alt="CRPS, Wasserstein, and Boundary Spike Calibration" width="95%"/>
  <br/>
  <sub>Figure 2: CRPS & 1-Wasserstein comparison (left) and boundary total-loss mass P(LGD=1) calibration (right).</sub>
</div>
<br/>
<div align="center">
  <img src="images/lgdif_ifrs9_stress_ecl.png" alt="IFRS 9 Portfolio ECL Stress Scenarios" width="95%"/>
  <br/>
  <sub>Figure 3: IFRS 9 ECL provisioning escalation (+76.96% under severe recession) and Frye-Jacobs Downturn LGD curve.</sub>
</div>
<br/>
<div align="center">
  <img src="images/lgdif_recovery_prioritization.png" alt="Collection Desk Cumulative Net Recovery Curve" width="95%"/>
  <br/>
  <sub>Figure 4: Cumulative realized net recovery ($K) vs EAD-only and random collection desk baselines.</sub>
</div>

---

## Quickstart & Reproduction

```powershell
# 1. Run full LGDIF pipeline
.\run.ps1

# 2. Run unit, zero-leakage, IFRS 9 monotonicity & ELMAS.md compliance tests
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v

# 3. Re-execute notebook
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\lgdif_bimodal_lgd_ifrs9_study.ipynb
```

---

## Scientific Conclusion

> [!IMPORTANT]
> **Key Empirical Findings on `LendingClub 2007–2011` (`5,627` Defaults, OOT `2011`)**:
> 1. **Single-Stage Regressors Completely Miss the 100%-Loss Boundary**: Clipped OLS (`0.06%`) and Single-Stage LightGBM (`0.49%`) fail to represent the `31.79%` observed OOT total-loss spike, whereas **ZOIB** (`39.99%`) and **Two-Stage Hurdle** (`41.55%`) explicitly capture the boundary regime, with ZOIB achieving the lowest OOT MAE (`0.0649`) and lower-tail Pinball q10 (`0.0262`).
> 2. **Unsecured Consumer LGD Has High Idiosyncratic Noise**: Consistent with Basel III empirical literature, regularized linear/ZOIB models outperform unconstrained trees on out-of-time CRPS (`0.0507–0.0527` vs `0.0545`) when post-default leakage is strictly purged.
> 3. **Macro Stress Drives Massive Provisioning Sensitivity**: Under a `+450 bps` unemployment recession shock, Frye-Jacobs Downturn LGD pushes mean severity from `92.02%` to `99.37%` and escalates IFRS 9 portfolio ECL by **`+76.96%` (`+$4.20M`)**.

---

*Author: **Elmas** (`elm-as`) - ElmasCore Data Science Portfolio*
