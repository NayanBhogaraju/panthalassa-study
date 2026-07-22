# Panthalassa: A Hull Survey

Can cheap, stranded wave energy be turned into saleable AI inference at a margin that
actually holds up? That's the whole question. This repo answers it in two stages: first by
measuring how fast the thing Panthalassa would sell is getting cheaper, then by running that
number through the firm's own cost structure to see whether one floating GPU pays for itself.

It's a *measurement* study — a hedonic price-index problem — feeding a *structural*
unit-economics model. Not a causal or replication exercise; there's no treatment and no
control group here, just an attempt to price something correctly and then see what that price
does to the arithmetic. The full write-up, including where this could be wrong, lives in
**STUDY.md**.

## The two moving parts

1. A **hedonic regression** over a verified panel of real inference prices, estimating the
   quality-adjusted deflation rate — pooled, per tier, with a wild cluster bootstrap doing the
   honest work of few-cluster inference — and checked against an outside fixed-benchmark
   series so it isn't grading its own homework.
2. A **structural Monte Carlo** of per-GPU offshore-node economics, turning that rate into a
   probability the arbitrage loses money, plus a break-even map over deflation versus
   utilization.

## Where things live

```
panthalassa-study/
├── run.py                 # entry point  ->  python run.py
├── app.py                 # interactive explainer  ->  streamlit run app.py
├── requirements.txt
├── STUDY.md                # the actual write-up: method, results, where it could be wrong
├── data/
│   ├── price_anchors.csv  # edit this to add or correct a price point
│   └── Panthalassa_Pricing_Data.xlsx   # source workbook, with provenance notes
├── src/
│   ├── config.py           # every tunable prior lives here, nowhere else
│   └── analysis.py         # the econometrics, the Monte Carlo, the figures
└── outputs/                # figures + results.json land here after a run
```

## Getting it running

```bash
# from the project root
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

In VS Code: open the folder, pick the `.venv` interpreter, hit **F5** ("Run study") or just
run `python run.py` from the terminal.

### The interactive version

```bash
streamlit run app.py
```

Opens a dashboard at `http://localhost:8501` built for a reader who doesn't want to read a
regression table: a live sink-or-float verdict for one offshore GPU, a cost breakdown that
shows electricity isn't actually the expensive part, the observed price series, and the
break-even map. Every slider re-runs a 40,000-draw Monte Carlo over the exact same arithmetic
as `src/analysis.py` — what's on screen is the model's own output, not an illustration of it.
Read-only; it never writes back to `outputs/`.

What a full run writes to `outputs/`:
- `fig1_price_by_tier.png` — verified prices by tier, log scale
- `fig2_npv_distribution.png` — the per-GPU NPV distribution, with the collapse line marked
- `fig3_collapse_frontier.png` — the break-even surface over deflation × utilization
- `results.json` — every number, in one place

## Turning the knobs

Every prior worth changing lives in **`src/config.py`**: the output-share blend `w`, Monte
Carlo size and horizon and discount rate, and every structural assumption — wave LCOE, capex,
depreciation, utilization, deflation, all of it. To add or correct a price point, edit
**`data/price_anchors.csv`** and re-run; the regression and every figure rebuild off the new
panel automatically.

## What to distrust, briefly

- Mid and small tiers are under-identified with the anchors on hand, and the July 2026
  release wave made it worse, not better: Google split "Flash" into a repriced Flash
  ($1.50/$7.50–9) plus a new Flash-Lite that quietly took over the old price point, and
  OpenAI replaced its old split with a three-way Sol/Terra/Luna lineup. Both are the product
  changing shape under a fixed label, not real price motion — a two-anchor slope can't tell
  the difference. **Don't read the mid or small slopes as trends.**
- The pooled quality-adjusted deflation figure has, as a result, gone statistically inert
  (−4.8%/yr, p = 0.81). Lean on the frontier-tier slope instead (−25%/yr, actually
  identified) — see STUDY.md §5.
- The Gemini 2.5 Flash anchor level is provisional: Google raised the price on 2026-07-02
  without publishing what it had been before. Sensitivity to that is worked through in
  STUDY.md §5.
- The Monte Carlo's deflation prior is **coupled** to the hedonic stage now — it resamples
  straight from the frontier slope's own wild-bootstrap distribution instead of a hand-set
  guess (`DEFLATION_MULT` in `config.py` sticks around as a fallback for standalone or
  interactive use). That one change alone dropped the headline collapse odds from ≈65% to
  ≈50% — see STUDY.md §6, and read that swing as a lesson about prior sensitivity, not as a
  result in itself.
- The collapse probability generally is prior-dependent; what actually holds up regardless of
  the exact prior is the *structure* and the *break-even map*, not any single percentage.
- Throughput growth and price deflation are modeled as independent, when they're really
  correlated — next thing to fix.
- Platform/hull capex is modeled now (Panthalassa's own $1–1.5M-per-node figure, spread
  across an estimated ~5,000 GPUs a node), and it turns out to barely matter — about 0.2% of
  node cost. See `PLATFORM_CAPEX_NODE` / `GPUS_PER_NODE` in `config.py` and STUDY.md §6. The
  inputs behind it still aren't company-verified, and no public wave-LCOE or duty-cycle
  numbers exist from the firm to check `WAVE_LCOE` / `UTILIZATION` against either.
- STUDY.md §10 and §11 go further than the model itself: a chapter on whether the deflation
  exposure could be hedged with token futures, and an illustrative — explicitly not
  modeled — comparison against flare-gas, SMR-nuclear, and curtailed-wind/solar compute
  plays.

The full argument, with all its hedges intact, is in **STUDY.md**.
