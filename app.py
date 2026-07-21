"""
Panthalassa study — interactive explainer.

A plain-language dashboard over the same math as src/analysis.py.
Run with:  streamlit run app.py
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import streamlit as st

from src import config as cfg
from src.analysis import load_panel, mode_of

matplotlib.use("Agg")

ROOT = Path(__file__).parent
RESULTS = ROOT / "outputs" / "results.json"

# --------------------------------------------------------------------------
# design tokens — bathymetric palette (depth soundings on chart paper)
# --------------------------------------------------------------------------
ABYSS = "#07202E"
DEEP = "#0D3446"
SHELF = "#17607A"
CURRENT = "#3FA7B8"
PAPER = "#EDE3D0"
CORAL = "#E0603C"
MUTED = "#8AA6B4"

st.set_page_config(
    page_title="The wave-to-inference arbitrage",
    page_icon="~",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,700;12..96,800&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=JetBrains+Mono:wght@400;600&display=swap');

    .stApp {{ background: {ABYSS}; color: {PAPER}; }}
    section[data-testid="stSidebar"] {{ background: {DEEP}; }}

    h1, h2, h3 {{
        font-family: 'Bricolage Grotesque', sans-serif !important;
        color: {PAPER} !important;
        letter-spacing: -0.02em;
    }}
    h1 {{ font-weight: 800 !important; font-size: 3.1rem !important; line-height: 1.02; }}
    h2 {{ font-weight: 700 !important; font-size: 1.55rem !important; margin-top: 2.2rem !important; }}

    .stApp p, .stApp li {{
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 1.05rem;
        line-height: 1.62;
        color: #DCD2C0;
    }}

    .eyebrow {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.22em;
        text-transform: uppercase;
        color: {CURRENT};
        margin-bottom: 0.5rem;
    }}
    .lede {{
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 1.32rem !important;
        line-height: 1.5;
        color: {PAPER} !important;
        max-width: 46rem;
    }}
    .sounding {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.35rem;
        font-weight: 600;
        color: {PAPER};
        line-height: 1.1;
    }}
    .sounding-label {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {MUTED};
    }}
    .card {{
        background: {DEEP};
        border-left: 2px solid {SHELF};
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.6rem;
    }}
    .caveat {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        line-height: 1.6;
        color: {MUTED};
        border-top: 1px solid {SHELF};
        padding-top: 0.7rem;
    }}
    hr {{ border-color: {SHELF} !important; }}
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p {{
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.78rem !important;
        color: {PAPER} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def fig_style(fig, ax):
    fig.patch.set_facecolor(ABYSS)
    ax.set_facecolor(ABYSS)
    for s in ax.spines.values():
        s.set_color(SHELF)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(PAPER)
    return fig


# --------------------------------------------------------------------------
# the model — same arithmetic as src/analysis.run_monte_carlo, vectorised
# --------------------------------------------------------------------------
def sample_tri(spec, n, rng):
    return rng.triangular(spec[1], spec[2], spec[3], n)


@st.cache_data(show_spinner=False)
def simulate(util_mean, defl_fall_pct, wave_lcoe, depr_yr, start_price,
             eff_growth, n_draws=40_000, horizon=5, discount=0.12, seed=7):
    """Per-GPU NPV distribution. Returns (npv array, energy share array)."""
    rng = np.random.default_rng(seed)
    n = n_draws

    energy_wh = np.clip(
        rng.lognormal(np.log(cfg.ENERGY_WH_TOK[1]), cfg.ENERGY_WH_TOK[2], n),
        5e-5, 3e-3)
    capex = sample_tri(cfg.CAPEX_GPU, n, rng)
    platform_node = sample_tri(cfg.PLATFORM_CAPEX_NODE, n, rng)
    gpus_node = sample_tri(cfg.GPUS_PER_NODE, n, rng)
    om = sample_tri(cfg.OM_FRAC, n, rng)
    toks = sample_tri(cfg.TOK_PER_S, n, rng)
    pue = sample_tri(cfg.PUE, n, rng)

    util = np.clip(rng.normal(util_mean, 0.15, n), 0.15, 0.92)
    defl = np.clip(rng.normal(1 - defl_fall_pct / 100, 0.18, n), 0.30, 0.98)
    eff = np.clip(rng.normal(eff_growth, 0.25, n), 1.0, 2.5)
    p0 = np.clip(rng.normal(start_price, start_price * 0.35, n), 0.05, None)

    price = p0.copy()
    thr = toks * util * 3600 * 24 * 365
    e_tok = energy_wh * pue / 1000.0 * (wave_lcoe / 1000.0)
    platform_capex_gpu = platform_node / gpus_node
    capex_year = capex / depr_yr + om * capex + platform_capex_gpu / depr_yr

    npv = np.zeros(n)
    for yr in range(horizon):
        rev = thr * price / 1e6
        cost = capex_year + thr * e_tok
        npv += (rev - cost) / ((1 + discount) ** (yr + 1))
        price = price * defl
        thr = thr * eff

    energy1 = (toks * util * 3600 * 24 * 365) * e_tok
    share = energy1 / (energy1 + capex_year)
    return npv, share


@st.cache_data(show_spinner=False)
def breakeven(wave_lcoe, depr_yr, start_price, eff_growth,
              g=70, horizon=5, discount=0.12):
    defl_axis = np.linspace(0.30, 0.98, g)
    util_axis = np.linspace(0.15, 0.92, g)
    e_tok = (mode_of(cfg.ENERGY_WH_TOK) * mode_of(cfg.PUE) / 1000
             * (wave_lcoe / 1000))
    platform_capex_gpu = mode_of(cfg.PLATFORM_CAPEX_NODE) / mode_of(cfg.GPUS_PER_NODE)
    cap_y = (mode_of(cfg.CAPEX_GPU) / depr_yr + mode_of(cfg.OM_FRAC) * mode_of(cfg.CAPEX_GPU)
             + platform_capex_gpu / depr_yr)
    D, U = np.meshgrid(defl_axis, util_axis)
    price = np.full_like(D, start_price)
    thr = mode_of(cfg.TOK_PER_S) * U * 3600 * 24 * 365
    Z = np.zeros_like(D)
    for yr in range(horizon):
        Z += (thr * price / 1e6 - (cap_y + thr * e_tok)) / ((1 + discount) ** (yr + 1))
        price = price * D
        thr = thr * eff_growth
    return defl_axis, util_axis, Z


@st.cache_data(show_spinner=False)
def get_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {}


res = get_results()

# --------------------------------------------------------------------------
# sidebar — plain-language controls
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="eyebrow">Assumptions</div>', unsafe_allow_html=True)
    st.markdown("Move these to see whether one floating computer makes or loses money.")

    if st.button("Reset to base case", width="stretch"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    st.divider()
    util = st.slider(
        "How much of the time are the chips actually working?",
        0.20, 0.90, 0.55, 0.01,
        help="Waves are intermittent and repairs happen at sea. 0.55 means busy 55% of the time.")
    defl_fall = st.slider(
        "How fast does the price of AI work fall each year? (%)",
        0.0, 70.0, 25.0, 1.0,
        help="25 means what costs $1.00 today sells for $0.75 a year from now. Set to the "
             "frontier hedonic point estimate — the best-identified number in the price "
             "data (see the treadmill chart below). This slider deliberately explores a "
             "*wide* hand-set range around it; the written study's own default now draws "
             "from a narrower, data-resampled range instead, which is why STUDY.md's "
             "headline collapse odds read lower than this app shows even at the same "
             "central setting. See the note below the map for why.")
    wave = st.slider(
        "Cost of the wave electricity ($ per MWh)",
        80, 500, 200, 10,
        help="For scale: solar and wind land around $25-50. Wave power is expensive.")
    depr = st.slider(
        "Years before the chips are obsolete",
        2.0, 5.0, 3.0, 0.5,
        help="AI chips age fast. Shorter life means the hardware cost is spread over fewer years.")
    price0 = st.slider(
        "Starting sale price ($ per million tokens, 2027)",
        0.20, 2.00, 0.60, 0.05,
        help="What one million words of AI output sells for on day one.")
    eff = st.slider(
        "Yearly speed-up in chip throughput (x)",
        1.0, 2.2, 1.45, 0.05,
        help="1.45 means next year's chip does 45% more work for the same power.")

npv, eshare = simulate(util, defl_fall, wave, depr, price0, eff)
p_loss = float((npv < 0).mean())
med = float(np.median(npv))
med_eshare = float(np.median(eshare))

# --------------------------------------------------------------------------
# hero
# --------------------------------------------------------------------------
st.markdown('<div class="eyebrow">Structural study &nbsp;/&nbsp; working draft</div>',
            unsafe_allow_html=True)
st.markdown("# Can you make money running AI on ocean waves?")
st.markdown(
    '<p class="lede">A company called Panthalassa wants to float computers out at sea, '
    'power them with wave energy, and sell the AI work they do. The pitch is that ocean '
    'electricity is cheap. This study asks whether the money actually works out — and finds '
    'that cheap electricity is not the part that matters.</p>',
    unsafe_allow_html=True)

st.markdown("---")

# --------------------------------------------------------------------------
# signature: the waterline
# --------------------------------------------------------------------------
st.markdown("## Does one floating computer sink or float?")
st.markdown(
    "Every setting in the sidebar feeds this. The bar is the profit or loss from a single "
    "chip over five years, after accounting for the cost of money. Above the waterline it "
    "pays for itself. Below, it doesn't."
)

lo, hi = -200_000.0, 200_000.0
frac = float(np.clip((med - lo) / (hi - lo), 0.02, 0.98))
water = float(np.clip((0 - lo) / (hi - lo), 0, 1))
floats = med >= 0
bar_col = CURRENT if floats else CORAL
verdict = "Floats" if floats else "Sinks"

st.markdown(
    f"""
    <div style="position:relative;height:210px;background:linear-gradient(180deg,{DEEP} 0%,{DEEP} {100-water*100:.1f}%,{ABYSS} {100-water*100:.1f}%,{ABYSS} 100%);
                border:1px solid {SHELF};margin:0.6rem 0 0.2rem 0;">
      <div style="position:absolute;left:0;right:0;bottom:{water*100:.1f}%;height:1px;
                  background:{PAPER};opacity:0.75;"></div>
      <div style="position:absolute;left:10px;bottom:calc({water*100:.1f}% + 6px);
                  font-family:'JetBrains Mono',monospace;font-size:0.66rem;
                  letter-spacing:0.14em;color:{PAPER};opacity:0.8;">WATERLINE &mdash; BREAKS EVEN</div>
      <div style="position:absolute;left:52%;width:74px;bottom:{min(frac,water)*100:.1f}%;
                  height:{abs(frac-water)*100:.1f}%;background:{bar_col};"></div>
      <div style="position:absolute;right:16px;top:14px;text-align:right;">
        <div style="font-family:'Bricolage Grotesque',sans-serif;font-size:2.6rem;
                    font-weight:800;color:{bar_col};line-height:1;">{verdict}</div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;
                    color:{MUTED};letter-spacing:0.1em;margin-top:6px;">
            TYPICAL RESULT PER CHIP, 5 YEARS</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        f'<div class="card"><div class="sounding-label">Typical profit per chip</div>'
        f'<div class="sounding" style="color:{bar_col}">${med:,.0f}</div></div>',
        unsafe_allow_html=True)
with c2:
    st.markdown(
        f'<div class="card"><div class="sounding-label">Chance it loses money</div>'
        f'<div class="sounding">{p_loss*100:.0f}%</div></div>',
        unsafe_allow_html=True)
with c3:
    st.markdown(
        f'<div class="card"><div class="sounding-label">Share of cost that is electricity</div>'
        f'<div class="sounding">{med_eshare*100:.0f}%</div></div>',
        unsafe_allow_html=True)

st.markdown(
    '<p style="margin-top:0.9rem">The third number is the surprise. Even with expensive '
    'wave power, electricity is a minority of what it costs to run one of these machines. '
    'The chips themselves dominate — you have to buy them whether or not the waves cooperate.</p>',
    unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(9, 2.6))
ax.hist(np.clip(npv, -400_000, 600_000), bins=140, color=SHELF, edgecolor="none")
ax.axvline(0, color=PAPER, lw=1)
ax.axvline(med, color=bar_col, lw=1.6, ls="--")
ax.set_xlabel("profit per chip over five years ($)")
ax.set_yticks([])
fig_style(fig, ax)
st.pyplot(fig, width="stretch")
plt.close(fig)

# --------------------------------------------------------------------------
# where the money goes
# --------------------------------------------------------------------------
st.markdown("## Why cheap electricity doesn't save you")
st.markdown(
    "The pitch leans on energy. But the cost of one of these machines splits roughly "
    "like this — and the split barely moves even if you make the electricity free."
)

cap_y = mode_of(cfg.CAPEX_GPU) / depr
om_y = mode_of(cfg.OM_FRAC) * mode_of(cfg.CAPEX_GPU)
platform_y = mode_of(cfg.PLATFORM_CAPEX_NODE) / mode_of(cfg.GPUS_PER_NODE) / depr
e_tok = mode_of(cfg.ENERGY_WH_TOK) * mode_of(cfg.PUE) / 1000 * (wave / 1000)
en_y = mode_of(cfg.TOK_PER_S) * util * 3600 * 24 * 365 * e_tok
parts = np.array([cap_y, om_y, platform_y, en_y])
labels = ["The chips themselves", "Keeping it alive at sea", "The floating hull itself", "Electricity"]
shares = parts / parts.sum()

fig, ax = plt.subplots(figsize=(9, 1.5))
left = 0.0
for s, lab, col in zip(shares, labels, [SHELF, MUTED, "#5C7A8A", CURRENT]):
    ax.barh([0], [s], left=left, color=col, edgecolor=ABYSS, height=0.55)
    if s > 0.07:
        ax.text(left + s / 2, 0, f"{lab}\n{s*100:.0f}%", ha="center", va="center",
                color=ABYSS if col == CURRENT else PAPER, fontsize=9, weight="bold")
    left += s
ax.set_xlim(0, 1)
ax.axis("off")
fig.patch.set_facecolor(ABYSS)
st.pyplot(fig, width="stretch")
plt.close(fig)

st.markdown(
    f"So the real advantage of going to sea isn't cheap generation — wave power is several "
    "times more expensive than solar or wind. It's that the ocean cools the machines for "
    "free, and you skip the land, the permits, and the grid connection. That's a genuine "
    "edge, but it's a much narrower one than the pitch implies. And the floating hull "
    f"itself — the steel that does the actual wave-catching, at Panthalassa's own stated "
    f"$1–1.5M per node — barely shows up here ({shares[2]*100:.1f}% of cost) once it's "
    "spread across the thousands of chips one node carries. It's a real, uncounted cost, "
    "but not a large one."
)

# --------------------------------------------------------------------------
# the treadmill
# --------------------------------------------------------------------------
st.markdown("## The treadmill: AI work keeps getting cheaper to buy")
st.markdown(
    "The thing these machines sell gets cheaper every year. Below is what the major labs "
    "have actually charged, adjusted for the fact that newer models are also better. Each "
    "dot is a real published price."
)

panel = load_panel()
fig, ax = plt.subplots(figsize=(9, 3.6))
for tier, col, mk in [("frontier", CORAL, "o"), ("mid", CURRENT, "s"), ("small", MUTED, "^")]:
    sub = panel[panel["tier"] == tier]
    if len(sub):
        ax.scatter(sub["date"], sub["p_blend"], s=52, color=col, marker=mk,
                   label=f"{tier} models", zorder=3, edgecolor=ABYSS, linewidth=0.8)
ax.set_yscale("log")
ax.set_ylabel("price per million tokens ($, log scale)")
leg = ax.legend(frameon=False, fontsize=8)
for t in leg.get_texts():
    t.set_color(PAPER)
ax.grid(alpha=0.13, color=MUTED)
fig_style(fig, ax)
st.pyplot(fig, width="stretch")
plt.close(fig)

pooled = res.get("econometrics", {}).get("pooled_tierFE", {})
front = res.get("econometrics", {}).get("per_tier_annual_price_change_pct", {})
if pooled:
    ci = pooled.get("wild_bootstrap_annual_pct_CI", [None, None])
    st.markdown(
        f"Fitting a line through all of it averages out to nearly flat — about "
        f"**{abs(pooled['annual_price_change_pct']):.0f}% a year**, and the honest range runs "
        f"all the way from a {abs(ci[0]):.0f}% fall to a {ci[1]:+.0f}% rise. That's not a typo: "
        "as of the July 2026 round of releases, the average across every tier is statistically "
        "indistinguishable from *no change at all*. But that average is hiding something. The "
        "top-end models — the only tier with enough clean data to trust — are still falling at "
        f"a real clip, around **{abs(front.get('frontier', 0)):.0f}% a year**. The wide gap "
        "between 'nearly flat on average' and 'falling fast at the top' is the honest picture "
        "right now, not a failure of the analysis, and the structural model below carries that "
        "uncertainty through rather than hiding it."
    )

st.markdown(
    f'<div class="caveat">A caution on the middle and small tiers. Taken literally, both now '
    f'imply prices <em>rose</em> sharply. That is almost certainly a measurement artefact, and '
    f'it got worse in July 2026: Google split its "Flash" line into a repriced Flash plus a new, '
    f'cheaper "Flash-Lite," and OpenAI replaced its old small/mid split with a three-way '
    f'Sol/Terra/Luna lineup. Two price points per tier can\'t tell a real price change apart from '
    f'a relabeled product. Until a proper matched-model monthly series exists, the mid and small '
    f'numbers should not be used. Commodity deflation in the structural model is imported from '
    f'the frontier estimate instead.</div>',
    unsafe_allow_html=True)

# --------------------------------------------------------------------------
# break-even map
# --------------------------------------------------------------------------
st.markdown("## The map of what has to go right")
st.markdown(
    "Two things decide the outcome: how busy the machines are, and how fast prices fall. "
    "Everything above the line makes money. The cross marks your current settings."
)

defl_axis, util_axis, Z = breakeven(wave, depr, price0, eff)
fig, ax = plt.subplots(figsize=(9, 4.4))
fall_axis = (1 - defl_axis) * 100
ax.contourf(fall_axis, util_axis, Z, levels=[-1e12, 0, 1e12],
            colors=[CORAL, SHELF], alpha=0.65)
cs = ax.contour(fall_axis, util_axis, Z, levels=[0], colors=[PAPER], linewidths=1.6)
ax.clabel(cs, fmt={0: "breaks even"}, fontsize=8, colors=PAPER)
ax.scatter([defl_fall], [util], s=190, marker="x", color=PAPER, linewidths=2.4, zorder=5)
ax.set_xlabel("how fast prices fall each year (%)  \u2192  harder")
ax.set_ylabel("how busy the chips are  \u2192  easier")
ax.invert_xaxis()
fig_style(fig, ax)
st.pyplot(fig, width="stretch")
plt.close(fig)

st.markdown(
    "Read it this way: if the machines run hot, the business survives fairly brutal price "
    "declines. If they idle below about 40% — plausible, given that waves come and go and "
    "repairs happen in open ocean — then even gentle price declines sink it."
)

st.markdown(
    f'<div class="caveat">Why this app and STUDY.md can show different odds at the same '
    f'settings. Everything on this page uses a hand-tunable, deliberately wide spread around '
    f'whatever the slider is set to &mdash; that\'s the point of an explorable dashboard. The '
    f'written study\'s default run instead resamples directly from the price data\'s own '
    f'bootstrap distribution, which turns out to be <em>narrower</em> than a reasonable manual '
    f'guess would be. That single change &mdash; using the data\'s own uncertainty instead of a '
    f'hand-set one &mdash; moved the paper\'s headline collapse odds from about 65% to about '
    f'50%, and the median outcome from a clear loss to roughly break-even. Neither number is '
    f'"the" answer; the gap between them is itself the honest takeaway about how much this '
    f'depends on modeling choices that feel small but aren\'t.</div>',
    unsafe_allow_html=True)

# --------------------------------------------------------------------------
# conclusion
# --------------------------------------------------------------------------
st.markdown("## What this adds up to")
st.markdown(
    "The idea is not absurd. It is fragile, and fragile in a different place than the pitch "
    "suggests. It is not really a bet on cheap ocean electricity — electricity is a minority "
    "of the cost and wave power isn't even cheap. It is a bet that the price of commodity AI "
    "work falls slower than these floating machines can be kept busy. That is a demanding "
    "bet, and it is exactly what the company's first sea trials will either demonstrate or not."
)

st.markdown(
    '<div class="caveat">'
    'What this is and isn\'t. This models the economics of the idea, not the company — '
    'Panthalassa is pre-revenue with no deployed hardware, so there is nothing to measure '
    'directly. It closed a $140M funding round in May 2026 (led by Peter Thiel) and its Ocean-3 '
    'pilot nodes are in the water in the northern Pacific as of this writing, with commercial '
    'deployment still targeted for 2027 &mdash; on the schedule this model already assumes. The '
    'company has also stated each node costs $1&ndash;1.5M to manufacture, excluding logistics '
    'and maintenance; that platform/hull cost is now in the model (see the cost-split chart '
    'above), spread across the roughly 5,000 chips one node is estimated to carry &mdash; it '
    'turns out to barely matter once amortized that widely. Every number here rests '
    'on assumptions you can see and change in the sidebar; the percentages move when you move '
    'them, which is the point. The durable output is the shape of the map, not any single figure '
    'on it. Full method, sources and limitations in STUDY.md.'
    '</div>',
    unsafe_allow_html=True)
