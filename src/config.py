"""
Tunable parameters for the Panthalassa structural study.
Edit these and re-run `python run.py`.
"""

# ---- Estimand / pricing ----
BLEND_OUTPUT_SHARE = 0.30      # w in p_blend = w*p_out + (1-w)*p_in (Panthalassa output share)

# ---- Monte Carlo ----
N_DRAWS   = 200_000
HORIZON_YR = 5                 # operating years from 2027
DISCOUNT   = 0.12
SEED       = 42

# ---- Structural parameter priors (triangular: low, mode, high; normal: mean, sd) ----
WAVE_LCOE      = ("tri", 100, 200, 450)     # $/MWh  (academic 2020-2025 range)
ENERGY_WH_TOK  = ("lognorm", 5e-4, 0.6)     # Wh per output token (Epoch); (median, sigma)
CAPEX_GPU      = ("tri", 30_000, 44_000, 70_000)  # $/GPU (8xH100 ~ $350k)
# Platform/hull capex: company states $1-1.5M/node, ex. logistics & maintenance
# (~800t structural steel + 150t alloy + 200t ballast); ~5,000 GPUs/node per a
# secondary capacity estimate (not company-confirmed). Amortized over the same
# DEPR_YR as the GPUs. See STUDY.md S1 for sourcing and caveats.
PLATFORM_CAPEX_NODE = ("tri", 1_000_000, 1_250_000, 1_500_000)  # $/node, hull+turbine
GPUS_PER_NODE       = ("tri", 4_000, 5_000, 6_000)               # GPUs/node
DEPR_YR        = ("tri", 2.0, 3.0, 5.0)     # depreciation life (yr)
OM_FRAC        = ("tri", 0.10, 0.20, 0.40)  # marine O&M as fraction of capex / yr
UTILIZATION    = ("normal", 0.55, 0.15)     # duty cycle (clipped 0.15-0.92)
TOK_PER_S      = ("tri", 800, 2500, 6000)   # output tokens/sec/GPU
PUE            = ("tri", 1.03, 1.10, 1.25)  # passive seawater cooling
START_PRICE    = ("tri", 0.30, 0.60, 1.50)  # $/Mtok commodity output, 2027 start
DEFLATION_MULT = ("normal", 0.65, 0.18)     # annual price retention (clip 0.30-0.98)
EFF_GROWTH     = ("normal", 1.45, 0.25)     # annual throughput multiplier (clip 1.0-2.5)

# ---- Bootstrap ----
BOOTSTRAP_REPS = 2000

# ---- Break-even grid resolution ----
GRID_N = 60
