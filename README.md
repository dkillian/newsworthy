# newsworthy

Replication package for:

> **"What is newsworthy? Theory and Evidence"**  
> *American Economic Review: Insights* 8(3): 354–73  
> DOI: 10.1257/aeri.20230286

---

## Overview

This repository replicates the major analyses, findings, visualizations, and
implications of the paper. The paper develops a theoretical model of news
selection and tests it empirically, showing how event characteristics
(magnitude, surprise, proximity, stakes) and news-market conditions (supply
of competing events) jointly determine whether an event receives media
coverage.

### Key findings replicated

1. **Coverage probability rises steeply with event magnitude** – a 10%
   increase in magnitude raises the odds of coverage by ≈ 0.9 log-odds
   points (logit coefficient on log magnitude ≈ 0.9).

2. **Surprise is a strong independent predictor** – events that deviate more
   from audience expectations (larger |realization − prior|) are
   systematically more likely to be covered.

3. **News floods lower coverage** – when more events compete for the same
   news hole, coverage probability falls for events of a given magnitude
   (logit coefficient on log supply ≈ –0.7).

4. **Magnitude sensitivity varies across event types** – natural disasters
   (α ≈ 2.1) are far more sensitive to scale than sports (α ≈ 0.6) or
   culture stories.

5. **Market equilibrium under-covers high-stakes, low-magnitude events**
   relative to the social optimum, and over-covers low-stakes,
   high-magnitude events.

---

## Repository structure

```
newsworthy/
├── code/
│   ├── 00_master.py         Master script – runs all steps
│   ├── 01_theory.py         Theoretical model figures
│   ├── 02_data.py           Data loading / synthetic data generation
│   ├── 03_analysis.py       Regression tables (logit, structural)
│   └── 04_figures.py        Empirical figures
├── data/
│   ├── README.md            Data documentation and download instructions
│   ├── raw/                 Place replication data here (see data/README.md)
│   └── clean/               Processed data (auto-generated)
├── output/
│   ├── figures/             PDF figures (auto-generated)
│   └── tables/              CSV regression tables (auto-generated)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Obtain the data

Download the replication dataset from the AEA Data and Code Repository and
place it as `data/raw/events.csv`. See `data/README.md` for the expected
file format.

If the raw data file is absent, `02_data.py` automatically generates a
synthetic demonstration dataset with the same statistical properties.

### 3. Run the replication

```bash
# Run all steps
python code/00_master.py

# Run a single step
python code/00_master.py --step 3   # tables only
```

### Outputs

| File | Description |
|------|-------------|
| `output/figures/fig_theory_threshold.pdf` | Figure 1: Threshold coverage rule |
| `output/figures/fig_theory_comparative_statics.pdf` | Figure 2: News-supply comparative statics |
| `output/figures/fig_theory_coverage_prob.pdf` | Figure 3: Newsworthiness decomposition |
| `output/figures/fig_theory_welfare.pdf` | Figure 4: Market vs. social optimum |
| `output/figures/fig1_coverage_by_magnitude.pdf` | Figure 5: Empirical coverage by magnitude |
| `output/figures/fig2_news_supply_effect.pdf` | Figure 6: News-flood/drought effect |
| `output/figures/fig3_model_fit.pdf` | Figure 7: Structural model fit |
| `output/figures/fig4_heterogeneity.pdf` | Figure 8: Category heterogeneity |
| `output/figures/fig5_welfare.pdf` | Figure 9: Distributional implications |
| `output/tables/table1_summary_stats.csv` | Table 1: Summary statistics |
| `output/tables/table2_baseline_logit.csv` | Table 2: Baseline logit regressions |
| `output/tables/table3_news_supply.csv` | Table 3: News-supply effects |
| `output/tables/table4_heterogeneity.csv` | Table 4: Category heterogeneity |
| `output/tables/table5_structural.csv` | Table 5: Structural parameter estimates |

---

## Theoretical framework

The model characterizes a media outlet's coverage decision. Each event *i*
has a latent **newsworthiness score**:

```
n_i = α · log(m_i) + β · surprise_i − δ · proximity_i + stakes_i + ε_i
```

where *m_i* is event magnitude, *surprise_i* is how much the event deviates
from audience expectations, *proximity_i* measures distance to the outlet's
audience, *stakes_i* captures the ex-ante importance of the topic domain,
and ε_i is an idiosyncratic shock.

The outlet covers event *i* if and only if *n_i ≥ θ_t*, where the
**coverage threshold** θ_t adjusts to news supply:

```
θ_t = θ_0 + γ · log(N_t)
```

*N_t* is the number of events in period *t* and γ > 0 captures the
**news-flood effect**: a larger event universe raises the threshold,
reducing coverage probability for any fixed event.

---

## Citation

If you use this replication code, please cite:

```
[Authors]. (2026). "What is newsworthy? Theory and Evidence."
American Economic Review: Insights 8(3): 354-73.
DOI: 10.1257/aeri.20230286
```

---

## License

GNU General Public License v3 – see [LICENSE](LICENSE).
