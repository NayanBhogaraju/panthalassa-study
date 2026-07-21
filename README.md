# Panthalassa Structural Study

A structural econometric assessment of the **wave-to-inference arbitrage**: can cheap,
stranded wave energy be converted into saleable AI inference at a durable margin?

This is a *measurement* study (a hedonic price-index problem) feeding a *structural*
unit-economics model — not a causal/replication study. See **STUDY.md** for the full
methodology, results, and limitations write-up.

## What it does

1. **Hedonic regression** on a verified panel of inference price anchors → estimates the
   quality-adjusted deflation rate (pooled, per-tier, with a wild cluster bootstrap for
   honest few-cluster inference), triangulated against an external fixed-benchmark series.
2. **Structural Monte Carlo** of per-GPU offshore-node economics → probability the
   arbitrage is NPV-negative, and a break-even frontier over deflation × utilization.

## Project layout

```
panthalassa-study/
├── run.py                 # entry point  ->  python run.py
├── app.py                 # interactive explainer  ->  streamlit run app.py
├── requirements.txt
├── STUDY.md               # full written study section
├── data/
│   ├── price_anchors.csv  # EDIT THIS to add/verify price points
│   └── Panthalassa_Pricing_Data.xlsx   # source workbook (provenance + notes)
├── src/
│   ├── config.py          # ALL tunable parameters & priors live here
│   └── analysis.py        # econometrics + Monte Carlo + figures
└── outputs/               # figures + results.json written here on run
```

## Setup & run

```bash
# from the project root
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

In VS Code: open this folder, select the `.venv` interpreter, then press **F5**
("Run study" launch config) or run `python run.py` in the terminal.

### Interactive explainer

```bash
streamlit run app.py
```

Opens a dashboard at `http://localhost:8501` that walks a non-technical reader through the
findings: a live sink-or-float verdict for a single offshore GPU, the cost breakdown that
shows electricity is a minority of node cost, the observed price series, and the break-even
map. Every slider re-runs a 40k-draw Monte Carlo over the same arithmetic as
`src/analysis.py`, so the numbers on screen are the model's, not illustrations of it.
Read-only — it never writes to `outputs/`.

Outputs (written to `outputs/`):
- `fig1_price_by_tier.png` — verified prices by tier (log scale)
- `fig2_npv_distribution.png` — per-GPU NPV distribution with collapse line
- `fig3_collapse_frontier.png` — break-even surface over deflation × utilization
- `results.json` — all numeric results

## Tuning

Everything you'd want to change is in **`src/config.py`**: the output-share blend `w`,
Monte Carlo size/horizon/discount, and every structural prior (wave LCOE, capex,
depreciation, utilization, deflation, etc.). To add or correct price data, edit
**`data/price_anchors.csv`** and re-run — the regression and figures rebuild automatically.

## Notes / caveats (short version)

- Mid/small tiers are under-identified with the current anchors, and the July 2026 release
  wave made it worse: Google split "Flash" into a repriced Flash ($1.50/$7.50–9) plus a new
  Flash-Lite that inherited the old price point, and OpenAI introduced a three-way
  Sol/Terra/Luna split — both are tier-relabeling events a two-anchor slope can't distinguish
  from genuine price motion. **Do not read the mid or small slopes as trends.**
- The pooled quality-adjusted deflation figure is now statistically inert (−4.8%/yr,
  p = 0.81) as a result. Lean on the frontier-tier slope (−25%/yr, well-identified) instead —
  see STUDY.md §5.
- The Gemini 2.5 Flash anchor level is provisional — Google raised the price 2026-07-02
  without publishing the prior rate. Sensitivity is reported in STUDY.md §5.
- The Monte Carlo's deflation prior is now **coupled** to the hedonic stage — it resamples
  directly from the frontier slope's own wild-bootstrap distribution instead of a hand-set
  guess (`DEFLATION_MULT` in `config.py` remains as a fallback for standalone/interactive
  use). This dropped the headline collapse probability from ≈65% to ≈50% on its own — see
  STUDY.md §6, and treat that swing as a caution about prior-sensitivity, not a result.
- The headline collapse probability is prior-dependent; the durable outputs are the
  *structure* and the *break-even frontier*, not the single percentage.
- Deflation and throughput growth are modeled as independent (they're really
  correlated) — next refinement.
- Platform/hull capex is now modeled (Panthalassa's own $1–1.5M/node figure, spread across an
  estimated ~5,000 GPUs/node) and turns out to be economically negligible (≈0.2% of node
  cost) — see `PLATFORM_CAPEX_NODE`/`GPUS_PER_NODE` in `config.py` and STUDY.md §6. The
  inputs themselves are still not company-verified, and no public wave-LCOE or duty-cycle
  numbers exist from the firm to check `WAVE_LCOE`/`UTILIZATION` against either.
- STUDY.md §10–11 add a hedging/derivatives discussion and an illustrative (not modeled)
  comparison against flare-gas, SMR-nuclear, and curtailed-wind/solar compute plays.

Full detail in **STUDY.md**.
