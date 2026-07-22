"""
Econometric (hedonic) + structural Monte Carlo analysis.

Estimand: quality-adjusted effective price of commodity (latency-tolerant)
inference - the segment a price-taking energy-arbitrage capacity provider competes in.

Run via `python run.py` from the project root.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as cfg

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "price_anchors.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# parameter samplers
# ---------------------------------------------------------------------------
def sample(spec, n, rng, clip=None):
    kind = spec[0]
    if kind == "tri":
        x = rng.triangular(spec[1], spec[2], spec[3], n)
    elif kind == "normal":
        x = rng.normal(spec[1], spec[2], n)
    elif kind == "lognorm":
        x = rng.lognormal(np.log(spec[1]), spec[2], n)
    else:
        raise ValueError(kind)
    if clip:
        x = np.clip(x, *clip)
    return x


def mode_of(spec):
    """A representative central value for the break-even grid."""
    return {"tri": spec[2], "normal": spec[1], "lognorm": spec[1]}[spec[0]]


# ---------------------------------------------------------------------------
# 1. load + build blended price panel
# ---------------------------------------------------------------------------
def load_panel():
    df = pd.read_csv(DATA, parse_dates=["date"])
    df["t"] = (df["date"] - pd.Timestamp("2023-01-01")).dt.days / 365.25
    w = cfg.BLEND_OUTPUT_SHARE
    df["p_blend"] = w * df["p_out"] + (1 - w) * df["p_in"]
    df["ln_p"] = np.log(df["p_blend"])
    df["commodity"] = df["tier"].isin(["mid", "small"]).astype(int)
    return df


# ---------------------------------------------------------------------------
# 2. hedonic regressions
# ---------------------------------------------------------------------------
def ann(slope):
    return np.exp(slope) - 1


def wild_bootstrap_t(df, rng, B):
    """Wild cluster bootstrap (Rademacher weights) on the pooled tier-FE model,
    plus the same resampling applied to the frontier slope of the interaction
    model, so both the pooled CI and a resampled distribution for the
    well-identified frontier slope come out of a single bootstrap pass."""
    y = df["ln_p"].values
    X = pd.get_dummies(df["tier"], drop_first=True).astype(float)
    X.insert(0, "t", df["t"].values)
    X.insert(0, "const", 1.0)
    Xv = X.values.astype(float)
    beta = np.linalg.lstsq(Xv, y, rcond=None)[0]
    resid = y - Xv @ beta

    tier_dum = pd.get_dummies(df["tier"], drop_first=True).astype(float)
    Xi = pd.DataFrame({"const": 1.0, "t": df["t"].values})
    for col in tier_dum.columns:
        Xi[col] = tier_dum[col].values
        Xi[f"t:{col}"] = df["t"].values * tier_dum[col].values
    Xiv = Xi.values.astype(float)
    beta_i = np.linalg.lstsq(Xiv, y, rcond=None)[0]
    resid_i = y - Xiv @ beta_i
    t_idx = list(Xi.columns).index("t")

    models = np.array(df["model"])
    groups = {g: np.where(models == g)[0] for g in pd.unique(models)}
    bs = np.empty(B)
    bs_front = np.empty(B)
    for b in range(B):
        yb = Xv @ beta + resid.copy()
        yb_i = Xiv @ beta_i + resid_i.copy()
        for idx in groups.values():
            sign = rng.choice([-1, 1])
            yb[idx] = (Xv[idx] @ beta) + sign * resid[idx]
            yb_i[idx] = (Xiv[idx] @ beta_i) + sign * resid_i[idx]
        bs[b] = np.linalg.lstsq(Xv, yb, rcond=None)[0][1]
        bs_front[b] = np.linalg.lstsq(Xiv, yb_i, rcond=None)[0][t_idx]
    return beta[1], np.percentile(bs, [2.5, 97.5]), bs_front


def run_econometrics(df, rng):
    m_a = smf.ols("ln_p ~ t + C(tier)", data=df).fit()
    m_a_cl = m_a.get_robustcov_results(cov_type="cluster", groups=df["model"])
    m_b = smf.ols("ln_p ~ t * C(tier)", data=df).fit()

    s_front = m_b.params.get("t", 0.0)
    s_mid = s_front + m_b.params.get("t:C(tier)[T.mid]", 0.0)
    s_small = s_front + m_b.params.get("t:C(tier)[T.small]", 0.0)

    t_hat, t_ci, frontier_bs = wild_bootstrap_t(df, rng, cfg.BOOTSTRAP_REPS)
    front_bs_ci = np.percentile(frontier_bs, [2.5, 97.5])

    # external triangulation: Epoch fixed-benchmark $60 -> $0.06 over ~3.1 yr
    epoch_factor, epoch_years = 0.06 / 60.0, 3.10
    epoch_mult = epoch_factor ** (1 / epoch_years)

    econ = {
        "blend_output_share_w": cfg.BLEND_OUTPUT_SHARE,
        "pooled_tierFE": {
            "t_coef": float(m_a.params["t"]),
            "annual_price_change_pct": float(ann(m_a.params["t"]) * 100),
            "t_p_clustered": float(
                m_a_cl.pvalues[list(m_a.params.index).index("t")]
            ),
            "wild_bootstrap_t_coef": float(t_hat),
            "wild_bootstrap_95CI": [float(t_ci[0]), float(t_ci[1])],
            "wild_bootstrap_annual_pct_CI": [
                float(ann(t_ci[0]) * 100),
                float(ann(t_ci[1]) * 100),
            ],
            "R2": float(m_a.rsquared),
        },
        "per_tier_annual_price_change_pct": {
            "frontier": float(ann(s_front) * 100),
            "mid_UNDERIDENTIFIED": float(ann(s_mid) * 100),
            "small_UNDERIDENTIFIED": float(ann(s_small) * 100),
        },
        "frontier_wild_bootstrap": {
            "annual_pct_95CI": [float(ann(front_bs_ci[0]) * 100), float(ann(front_bs_ci[1]) * 100)],
            "note": "resampled t-slope from the frontier interaction term; fed into the "
                    "structural Monte Carlo's deflation prior instead of a hand-set number "
                    "(see structural_monte_carlo.deflation_source).",
        },
        "external_epoch_quality_adjusted": {
            "annual_price_change_pct": float((epoch_mult - 1) * 100),
        },
    }
    return econ, frontier_bs


# ---------------------------------------------------------------------------
# 3. structural Monte Carlo
# ---------------------------------------------------------------------------
def sample_deflation(N, rng, defl_bootstrap=None):
    """Annual price-retention multiplier (1.0 = flat, lower = faster deflation).

    If a wild-bootstrap distribution of the frontier hedonic slope is supplied,
    resample from it directly (bootstrap-of-bootstrap) rather than drawing from
    the hand-set DEFLATION_MULT prior -- this is the "couple the two stages"
    step flagged as a limitation in STUDY.md S8. A small extra normal jitter is
    mixed in so the structural draws aren't a pure repeat of only
    BOOTSTRAP_REPS distinct values. Falls back to DEFLATION_MULT (the wider,
    hand-set, frontier/Epoch-triangulated prior) when no bootstrap is passed,
    e.g. when analysis functions are called standalone (as app.py does).
    """
    if defl_bootstrap is not None and len(defl_bootstrap):
        boot_t = rng.choice(defl_bootstrap, size=N, replace=True)
        retention = np.exp(boot_t) * rng.normal(1.0, 0.03, N)
        return np.clip(retention, 0.30, 0.98)
    return sample(cfg.DEFLATION_MULT, N, rng, clip=(0.30, 0.98))


def run_monte_carlo(rng, defl_bootstrap=None):
    N = cfg.N_DRAWS
    p = dict(
        wave_lcoe=sample(cfg.WAVE_LCOE, N, rng),
        energy_wh=sample(cfg.ENERGY_WH_TOK, N, rng, clip=(5e-5, 3e-3)),
        capex=sample(cfg.CAPEX_GPU, N, rng),
        platform_node=sample(cfg.PLATFORM_CAPEX_NODE, N, rng),
        gpus_node=sample(cfg.GPUS_PER_NODE, N, rng),
        depr=sample(cfg.DEPR_YR, N, rng),
        om=sample(cfg.OM_FRAC, N, rng),
        util=sample(cfg.UTILIZATION, N, rng, clip=(0.15, 0.92)),
        toks=sample(cfg.TOK_PER_S, N, rng),
        pue=sample(cfg.PUE, N, rng),
        p0=sample(cfg.START_PRICE, N, rng),
        defl=sample_deflation(N, rng, defl_bootstrap),
        eff=sample(cfg.EFF_GROWTH, N, rng, clip=(1.0, 2.5)),
    )
    price = p["p0"].copy()
    thr = p["toks"] * p["util"] * 3600 * 24 * 365          # tokens/yr/GPU
    e_tok = p["energy_wh"] * p["pue"] / 1000.0 * (p["wave_lcoe"] / 1000.0)  # $/token
    platform_capex_gpu = p["platform_node"] / p["gpus_node"]     # $/GPU, hull+turbine
    capex_year = p["capex"] / p["depr"] + p["om"] * p["capex"] + platform_capex_gpu / p["depr"]
    npv = np.zeros(N)
    for yr in range(cfg.HORIZON_YR):
        rev = thr * price / 1e6
        cost = capex_year + thr * e_tok
        npv += (rev - cost) / ((1 + cfg.DISCOUNT) ** (yr + 1))
        price *= p["defl"]
        thr *= p["eff"]

    energy1 = (p["toks"] * p["util"] * 3600 * 24 * 365) * e_tok
    platform_year = platform_capex_gpu / p["depr"]
    return npv, {
        "draws": N,
        "horizon_yr": cfg.HORIZON_YR,
        "discount": cfg.DISCOUNT,
        "deflation_source": (
            "frontier wild-bootstrap (coupled)" if defl_bootstrap is not None
            else "hand-set DEFLATION_MULT prior (config.py)"
        ),
        "P_collapse_npv_negative": float((npv < 0).mean()),
        "npv_per_gpu_pctiles": {
            str(q): float(np.percentile(npv, q)) for q in [5, 25, 50, 75, 95]
        },
        "energy_share_of_cost_median": float(
            np.median(energy1 / (energy1 + capex_year))
        ),
        "platform_share_of_cost_median": float(
            np.median(platform_year / (energy1 + capex_year))
        ),
    }


def breakeven_grid():
    g = cfg.GRID_N
    defl_axis = np.linspace(0.30, 0.98, g)
    util_axis = np.linspace(0.15, 0.92, g)
    e_tok = (
        mode_of(cfg.ENERGY_WH_TOK) * mode_of(cfg.PUE) / 1000
        * (mode_of(cfg.WAVE_LCOE) / 1000)
    )
    cap_y = mode_of(cfg.CAPEX_GPU) / mode_of(cfg.DEPR_YR) + mode_of(cfg.OM_FRAC) * mode_of(cfg.CAPEX_GPU)
    Z = np.zeros((g, g))
    for i, u in enumerate(util_axis):
        for j, d in enumerate(defl_axis):
            price = mode_of(cfg.START_PRICE)
            thr = mode_of(cfg.TOK_PER_S) * u * 3600 * 24 * 365
            npv = 0.0
            for yr in range(cfg.HORIZON_YR):
                npv += (thr * price / 1e6 - (cap_y + thr * e_tok)) / ((1 + cfg.DISCOUNT) ** (yr + 1))
                price *= d
                thr *= mode_of(cfg.EFF_GROWTH)
            Z[i, j] = npv
    return defl_axis, util_axis, Z


# ---------------------------------------------------------------------------
# 4. figures
# ---------------------------------------------------------------------------
def make_figures(df, npv, grid):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    colors = {"frontier": "#1f4e78", "mid": "#2e8b57", "small": "#c0504d"}

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for tier, gg in df.groupby("tier"):
        ax.scatter(gg["date"], gg["p_blend"], label=tier, color=colors[tier], zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("blended price $/Mtok (log)")
    ax.set_title(f"Verified blended inference price by tier (w={cfg.BLEND_OUTPUT_SHARE})")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(OUT / "fig1_price_by_tier.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(np.clip(npv / 1000, -50, 150), bins=80, color="#1f4e78", alpha=0.85)
    pc = (npv < 0).mean()
    ax.axvline(0, color="red", lw=2, label=f"collapse line (P[NPV<0]={pc:.0%})")
    ax.set_xlabel("NPV per GPU ($000, horizon)"); ax.set_ylabel("draws")
    ax.set_title("Structural Monte Carlo: per-GPU NPV distribution")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "fig2_npv_distribution.png", dpi=140); plt.close(fig)

    defl_axis, util_axis, Z = grid
    fig, ax = plt.subplots(figsize=(7, 4.6))
    im = ax.contourf(defl_axis, util_axis, Z / 1000, levels=25, cmap="RdYlGn")
    cs = ax.contour(defl_axis, util_axis, Z / 1000, levels=[0], colors="black", linewidths=2)
    ax.clabel(cs, fmt="break-even")
    ax.set_xlabel("annual price retention (1.0=flat, lower=faster deflation)")
    ax.set_ylabel("utilization / duty cycle")
    ax.set_title("Arbitrage break-even frontier (NPV/GPU $000)")
    fig.colorbar(im, label="NPV/GPU ($000)")
    fig.tight_layout(); fig.savefig(OUT / "fig3_collapse_frontier.png", dpi=140); plt.close(fig)


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(cfg.SEED)
    df = load_panel()
    econ, frontier_bs = run_econometrics(df, rng)
    npv, mc = run_monte_carlo(rng, defl_bootstrap=frontier_bs)
    grid = breakeven_grid()
    make_figures(df, npv, grid)

    results = {"econometrics": econ, "structural_monte_carlo": mc}
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    e = econ["pooled_tierFE"]
    print("\n=== Panthalassa study — results ===")
    print(f"Pooled quality-adjusted deflation : {e['annual_price_change_pct']:.1f}%/yr"
          f"  (95% CI {e['wild_bootstrap_annual_pct_CI'][0]:.0f}% to "
          f"{e['wild_bootstrap_annual_pct_CI'][1]:+.0f}%)")
    print(f"Frontier-tier slope               : "
          f"{econ['per_tier_annual_price_change_pct']['frontier']:.0f}%/yr")
    print(f"Epoch external (QA frontier)      : "
          f"{econ['external_epoch_quality_adjusted']['annual_price_change_pct']:.0f}%/yr")
    print(f"Deflation prior source (structural): {mc['deflation_source']}")
    print(f"P(collapse, NPV/GPU < 0)          : {mc['P_collapse_npv_negative']:.0%}")
    print(f"Median NPV / GPU                  : ${mc['npv_per_gpu_pctiles']['50']:,.0f}")
    print(f"Energy share of node cost (median): {mc['energy_share_of_cost_median']:.0%}")
    print(f"Platform/hull share (median)      : {mc['platform_share_of_cost_median']:.0%}")
    print(f"\nFigures + results.json written to: {OUT}")


if __name__ == "__main__":
    main()
