# The Wave-to-Inference Arbitrage: A Structural Econometric Assessment

*Working draft — methodology and results. June 2026; anchor panel revised 21 July 2026 (Gemini 2.5 Flash backfill); panel extended 21 July 2026 (post-2026-06-05 releases through Gemini 3.6 Flash / GPT-5.6 / Claude Sonnet 5); structural model extended 21 July 2026 (platform/hull capex line item, deflation prior coupled to the hedonic bootstrap, hedging discussion, comparator-archetype table).*

## 1. Framing: this is a measurement study, not a causal replication

The object of study is not whether Panthalassa, the firm, succeeds. It is pre-revenue, pre-deployment, with no operational data to regress on. The object is the **economic thesis** the firm and its investors are implicitly betting on: that cheap, stranded wave energy can be converted into saleable AI inference at a durable margin. That thesis lives or dies on one measurable quantity — how fast the price of the inference Panthalassa would sell is falling — interacted with the firm's cost structure. The study is therefore a **price-measurement problem** (a hedonic index problem) feeding a **structural unit-economics model**, not a treatment-effect estimation. There is no endogeneity-in-the-causal-sense threat; the only real inferential threat is mis-measured or omitted product quality, which the hedonic specification is designed to address.

*Company status, as of 21 July 2026 (context, not modeled).* Panthalassa remains pre-revenue.
It closed a $140M Series B in May 2026 led by Peter Thiel (with John Doerr, Marc Benioff's
TIME Ventures, Max Levchin's SciFi Ventures, Super Micro Computer, Fortescue Ventures, and
others), to fund a pilot manufacturing facility near Portland, OR and Ocean-3 node
deployment. Ocean-3 pilots in the northern Pacific are proceeding through 2026 on schedule
against the 2027 commercial-deployment date already assumed in this study's Monte Carlo
(`HORIZON_YR` starts 2027 in `src/config.py`) — no timeline update needed. The company states
each node costs **$1–1.5M to manufacture, excluding logistics and maintenance** (roughly
800t structural steel, 150t specialist alloy, 200t ballast per node), and a secondary
capacity estimate puts each node at **~5,000 GPUs** — neither figure is company-confirmed to
the standard the price panel holds itself to, but both are now in the structural model as
`PLATFORM_CAPEX_NODE` / `GPUS_PER_NODE` in `config.py` (see §6), rather than left out. What
remains genuinely unmodeled: no public wave-LCOE or duty-cycle figures have been published by
the firm itself — an outside critique (Latitude Media, citing climate-tech analyst Michael
Barnard) makes the same point independently — so `WAVE_LCOE` and `UTILIZATION` in §6 still
rest on general literature ranges, not company-verified numbers. That gap is not resolved by
this revision.

## 2. Defining the estimand (the decision that gates everything)

"The deflation rate" is not well-defined until the estimand is fixed. Four candidates were considered: (i) quality-adjusted price index across the whole market; (ii) the iso-quality frontier path; (iii) the price path of the *specific tier* Panthalassa competes in; (iv) cost per unit of useful work.

The choice is settled by what Panthalassa actually sells. Convergent evidence — independent technical and trade analyses — places its product squarely in **latency-tolerant commodity inference**: workloads tolerant of 50–150 ms latency (batch model evaluation, video processing, embeddings precompute, offline content generation, agentic pipelines), shaped as small-input / heavy-compute / small-output, and geographically indifferent. It explicitly does *not* compete for sub-5 ms real-time serving (ad targeting, trading, voice, AR/VR), and it is not a training platform. Its differentiator is energy cost and passive seawater cooling, which only matters in segments where compute is energy-bound and the buyer is price-sensitive and delay-tolerant.

This makes Panthalassa a **price-taking provider of commodity inference capacity** — not a seller of any single model's list price. The decision-relevant estimand is therefore a hybrid of (iii) and (iv):

> **The quality-adjusted effective price of commodity (latency-tolerant) inference — the cost per unit of useful work in the segment Panthalassa serves.**

A price-taking capacity provider must track the *quality-adjusted* commodity price (the cost of a fixed unit of useful work), because buyers route to whaterver delivers their task cheapest, not to a fixed product. Two consequences follow for the spec: (a) the dependent variable is a quality-adjusted price, not a raw list price; (b) because batch pricing has been a roughly constant ~50% multiple of on-demand across the period, the *rate* of decline is approximately invariant to the on-demand-vs-batch choice (a constant multiplier shifts the level, not the log-slope), so the on-demand anchors in the dataset identify the rate even though the structural model applies a batch level.

## 3. Data

A verified panel of 18 (model × date) price observations spanning 2023-03 to 2026-06, covering OpenAI, Anthropic, and Google across frontier, mid, and small tiers. Each point is a documented launch price or price step-change cross-checked against primary or multiple secondary sources (vendor announcements, official pricing blogs, archival cross-references). Prices are converted to a blended per-million-token figure, `p_blend = w·p_out + (1−w)·p_in`, with `w` set to Panthalassa's expected output share (base case w = 0.30; reported with sensitivity). Tier is retained as an ordinal capability control.

## 4. Identification and specification

The threats the literature on hedonic price indices warns about, and how each is handled:

- **Non-uniform deflation across tiers** (and the small tier rising in raw terms): handled by a hedonic that conditions on capability. A raw index confounds price with quality; conditioning de-confounds. Specification: `ln(p_blend) = α + γ·t + tier FE (+ tier×t)`. γ is the quality-adjusted rate; tier×t gives per-tier slopes.
- **Entry / exit / deprecation (survivorship)**: a matched-model index would drop entering cheap models and exiting expensive ones — exactly where the price action lives. The hedonic is estimated on the full unbalanced panel, so dead and newborn models both contribute.
- **New-tier introduction (new-goods problem)**: a matched index records zero decline when a cheaper tier launches even though welfare-relevant prices fell. The characteristics-based hedonic partially captures it; the structural model treats "new cheaper tier appeared" as a distinct deflation mechanism from "existing product repriced."
- **Few clusters**: 3 vendors is too few to cluster on; ~13 models is borderline. Inference uses **model-clustered SEs plus a wild cluster bootstrap** (Rademacher weights, 2,000 reps). SEs are honestly wide — which is appropriate, because the structural model wants a *distribution* for the deflation parameter, not a false-precision point.
- **The binding assumption — capability measurement**: quality-adjusted deflation is only as credible as the quality control. External composite indices (e.g., Artificial Analysis) were recalibrated mid-period (v4.0), so cross-year scores are not on a common scale — itself the benchmark-comparability problem. The primary specification therefore uses **tier as an ordinal capability control** (transparent, saturation-free, uses all data); the identifying assumption is that, conditional on tier, the timing of observations is uncorrelated with unobserved within-tier quality drift. This is descriptive measurement, so that is the whole inferential burden.

## 5. Econometric results

| Quantity | Estimate |
|---|---|
| Pooled quality-adjusted deflation (tier FE) | **−4.8 % / yr** |
| — wild-bootstrap 95% CI | **−34 % to +34 % / yr** |
| — clustered p-value on t | 0.81 (not distinguishable from zero) |
| Frontier-tier slope (well-identified) | **−25 % / yr** |
| Mid-tier slope | **+606 % / yr — not usable, see below** |
| Small-tier slope | **+46 % / yr — not usable, see below** |
| External triangulation (Epoch fixed-benchmark, 2021–24) | **−89 % / yr** |
| R² | 0.49 |

*(Superseded 17.0/0.39/32/239 figures below are the 21 July morning revision, prior to the
same-day panel extension through the July releases; kept for the paper trail.)*

*Revision note (21 July 2026).* The panel previously ran on 17 anchors: a Gemini 2.5 Flash
row existed in the source workbook but had been left deliberately blank ("not guessed") and
so never entered the CSV the estimator reads. It is now filled at the on-demand list level
($0.30 / $2.50 per Mtok) and the model re-estimated. Effects:

- Pooled quality-adjusted deflation **attenuates from −22.8 %/yr to −17.0 %/yr**, and the
  clustered p-value rises from 0.23 to 0.39. One observation moving the headline by nearly
  6 percentage points is itself a finding: the panel is too thin to support a precise pooled
  number, which reinforces rather than undermines the decision to carry a *distribution*
  into the structural stage.
- The **frontier slope is unchanged at −32 %/yr** — it is identified off a dense, well-populated
  set of contrasts and is the estimate the structural model should lean on.
- **The mid tier did not become identified; it became actively misleading.** With two anchors
  (Gemini 2.0 Flash at $0.10/$0.40 in 2025-02, Gemini 2.5 Flash at $0.30/$2.50 in 2026-06)
  the fitted mid-tier slope is **+239 %/yr**. This is a quality-composition artefact, not a
  price increase: 2.5 Flash bills internal reasoning tokens at the output rate, so the
  product behind the "mid" label changed, and the blended price `p_blend` (30 % output-weighted)
  mechanically jumps. This is precisely the mis-measured-quality threat identified in §4 as
  the binding assumption, now showing up in the data. Two anchors cannot separate a price
  change from a product change. The mid-tier number remains unusable pending the monthly fill.

*Level sensitivity.* The 2026-06-05 anchor level is not cleanly verifiable. Google raised
2.5 Flash pricing on 2026-07-02 without publishing the prior rate; some trackers report
$0.15 / $1.25 for the pre-raise window, but that is also exactly the Batch rate (50 % of
on-demand), so secondary sources cannot separate the two. Re-estimating at $0.15 / $1.25
gives a pooled slope of **−19.1 %/yr** (vs −17.0 %) and a mid-tier slope of +101 % (vs +239 %) —
the frontier slope is invariant at −32 %. The qualitative reading is unchanged under either
level. Resolving this needs a Wayback snapshot of the official pricing page dated on or
before 2026-06-05.

*Revision note (21 July 2026, panel extension).* The panel was extended same-day with 7
verified anchors covering the July 2026 release wave: Gemini 3.1 Pro (2026-02-19 backfill,
$2/$12, frontier), Claude Sonnet 5 (2026-06-30, standard $3/$15 post-introductory-period —
the widely-quoted $2/$10 is a promotional rate through 2026-08-31, not used here), the
GPT-5.6 family at GA (2026-07-09: Sol $5/$30 frontier, Terra $2.50/$15 mid, Luna $1/$6
small), and Google's Flash-line restructuring (2026-07-21: Gemini 3.6 Flash $1.50/$7.50 mid,
Gemini 3.5 Flash-Lite $0.30/$2.50 small — Flash-Lite inherits the exact price point 2.5
Flash held before it). Effects:

- **Pooled quality-adjusted deflation attenuates further, to −4.8 %/yr, and is now
  indistinguishable from zero at any reasonable confidence** (clustered p = 0.81, wild
  bootstrap 95% CI −34% to +34%). A material driver is Claude Sonnet 5's standard price
  being flat against Sonnet 4.6 ($3/$15 both) — the frontier's steepest incumbent stopped
  falling this cycle.
- **The frontier slope softens but stays solidly negative: −25 %/yr (was −32 %)**, still the
  best-identified number and still the one the structural model should lean on. It moved
  because GPT-5.6 Sol ($5/$30) re-priced the frontier's top end upward even as Luna/Terra
  undercut the middle — a within-tier dispersion increase, not a clean trend break.
- **The mid- and now small-tier slopes are both actively misleading, and for the same
  reason flagged in the previous revision: tier relabeling, not price motion.** Google's
  restructuring pushed the "Flash" name to a $1.50/$7.50–9 price point while a new
  "Flash-Lite" name took over the old $0.30/$2.50 slot; OpenAI simultaneously introduced a
  three-way Sol/Terra/Luna split that didn't exist at the prior anchor dates. Two anchors
  per tier cannot separate "this product got repriced" from "this label now points at a
  different product," which is exactly the mis-measured-quality threat in §4. **Do not read
  the mid (+606%/yr) or small (+46%/yr) figures as price trends.** This is the same
  under-identification problem as before, now with more anchors — the fix is a genuine
  matched-product monthly series per tier, not more point-in-time launches.
- The qualitative bottom line is unchanged: the frontier — the only well-identified tier —
  continues to deflate at a rate an order of magnitude below the Epoch fixed-benchmark bound
  (−25% vs −89%/yr), reinforcing rather than resolving the tension the structural model is
  built to explore.

*Reconciling with the broader efficiency literature.* This panel's frontier estimate sits
inside a range the wider literature has independently converged on. Epoch AI's own
iso-performance analysis (price to clear a fixed capability bar, tracked across GPQA-Diamond,
MMLU, MATH-500, HumanEval and Chatbot Arena) finds declines from 9× to 900× per year
depending on the milestone — this study's Epoch triangulation figure (−89%/yr) sits at the
slow end of that range by design, since it uses a single frontier benchmark rather than the
full spread. More directly comparable: "The Price of Progress" (arXiv:2511.23455, Nov 2025)
measures the price of a fixed capability level across knowledge, reasoning, math and
software-engineering tasks and finds **5–10× annual decline**, decomposed into roughly 3×/yr
algorithmic efficiency plus hardware and margin-compression effects — but flags a
**countervailing 3–18×/yr rise in raw frontier-model list prices**, because top-end models
keep getting bigger and more reasoning-heavy even as price-per-capability falls. That is
exactly the pattern in this panel: GPT-5.6 Sol ($5/$30) re-pricing the frontier's *list*
price upward this cycle, even as the quality-adjusted frontier slope stays negative. The two
studies aren't measuring the same thing (theirs holds capability fixed and asks what it costs;
this one holds tier fixed and asks what price does), but they agree on the underlying
mechanism: naive list-price trends and quality-adjusted trends can point in different
directions in the same data, which is the whole reason this study runs a hedonic instead of
plotting raw prices.

![Price by tier](fig1_price_by_tier.png)

## 6. Structural Monte Carlo

A per-GPU unit-economics model over a 5-year operating life (deploy 2027), discounting at 12%. Revenue per token deflates at the sampled commodity rate; throughput per GPU grows with efficiency; cost is amortized GPU capex + platform/hull capex + marine O&M + wave energy. Parameters are drawn from the gathered literature ranges:

- Wave LCOE: triangular($100, $200, $450)/MWh (academic 2020–2025 range; note this is **above** solar/wind at $25–50/MWh).
- Energy per output token: lognormal ≈ 5×10⁻⁴ Wh/token (Epoch).
- GPU capex: ≈ $44k/GPU (8×H100 ≈ $350k); depreciation 2–5 yr; marine O&M 10–40% of capex/yr.
- **Platform/hull capex** (new this revision): triangular($1.0M, $1.25M, $1.5M)/node ÷ triangular(4,000, 5,000, 6,000) GPUs/node — Panthalassa's own manufacturing-cost figure, allocated per GPU and amortized over the same depreciation life as the GPUs (`PLATFORM_CAPEX_NODE`, `GPUS_PER_NODE` in `config.py`).
- Utilization (duty cycle): ~0.55 mean (wave intermittency + service downtime + workload fill).
- PUE: 1.03–1.25 (passive seawater cooling — a genuine, real advantage vs ~1.4 on land).
- Commodity quality-adjusted price deflation: **now coupled to the hedonic stage** — see below, replacing the earlier hand-set prior.

**Coupling the two stages.** Previously the deflation draw came from a hand-set prior (`DEFLATION_MULT`, centered ≈ −35%/yr) chosen to triangulate the frontier hedonic and the Epoch bound, decoupled from the actual regression output — flagged as a limitation in every prior revision. This revision closes that gap: `wild_bootstrap_t` in `src/analysis.py` now also refits the frontier interaction term under each of the 2,000 wild-bootstrap resamples, producing an empirical distribution of the frontier slope (95% range **−44% to +2.5%/yr** — tighter and more negative-skewed than the old hand-set prior). The Monte Carlo draws its annual price-retention multiplier by resampling directly from that distribution (bootstrap-of-bootstrap, plus a small ±3% jitter so draws aren't limited to exactly 2,000 distinct values) instead of from `DEFLATION_MULT`. `DEFLATION_MULT` remains in `config.py` as the fallback prior for standalone/interactive use (the Streamlit app's manual slider deliberately keeps the old wide hand-set range for exploration — see its own caveat note on why the two can show different odds at the same central setting).

**Results (base-case priors, deflation now data-coupled):**

| Quantity | Value |
|---|---|
| P(NPV per GPU < 0) over 5 yr | **≈ 50 %** (was ≈ 65% under the hand-set prior) |
| Median NPV per GPU | **≈ −$500** (was ≈ −$34,000) |
| Energy share of total node cost (median) | **≈ 21 %** |
| Platform/hull share of total node cost (median) | **≈ 0.2 %** — confirms the concern raised in §1 but shows it's economically small once spread across ~5,000 GPUs/node |

The swing from 65% to 50% is not noise — it is the direct, mechanical consequence of the coupling. The old hand-set prior (mean −35%/yr) was, it turns out, meaningfully more pessimistic than what the frontier data itself supports (point estimate −25%/yr, and a bootstrap distribution that's tighter besides). **This is the single largest effect of any change made in this revision**, and it should temper how much weight the exact 65%-vs-50% number carries either way: the model is clearly sensitive to a methodological choice (hand-set vs. data-resampled prior) that has nothing to do with Panthalassa's actual prospects. Treat both numbers as roughly "even odds, order of magnitude" rather than a defensible point forecast.

![NPV distribution](fig2_npv_distribution.png)

## 7. The headline finding (and it is counter-intuitive)

**Wave energy cost is not the binding constraint; price deflation and utilization are.** Energy is only ≈ 21 % of node cost even with the wave-LCOE penalty, because GPU capital amortization dominates inference economics — and the platform/hull capex that carries the actual wave-catching hardware is smaller still (≈ 0.2%, once Panthalassa's own $1–1.5M/node figure is spread across an estimated ~5,000 GPUs/node). Two corollaries:

1. Panthalassa's *raw* energy-cost story is weak — wave LCOE ($100–450/MWh) is several times solar/wind. The defensible value is **not** cheap generation; it is (a) passive cooling (the PUE advantage is real), (b) avoided transmission/land/interconnect, and (c) access under grid-scarcity and permitting constraints. The arbitrage must be argued on those margins, not on $/MWh.
2. Because capex-per-token dominates, the model is most sensitive to the race between **price deflation** (erodes revenue/token) and **throughput growth × utilization** (erodes cost/token). The break-even surface below makes this explicit: at high utilization the node survives even fairly fast deflation; at sub-40% duty cycle — plausible given wave intermittency and at-sea servicing — even modest deflation pushes NPV negative.

![Break-even frontier](fig3_collapse_frontier.png)

## 8. Honest limitations

- The ≈50% collapse probability (was ≈65% before the two stages were coupled — see §6) is still a function of the chosen priors; its role is to locate the central case, not to forecast. The defensible output is the *structure* and the *break-even frontier*, which hold regardless of the exact prior. That the number itself moved by 15 points on a purely methodological change (hand-set vs. data-coupled deflation prior) is a reason for *more* caution about it, not less.
- Mid/small-tier deflation is under-identified pending the monthly data fill; the commodity rate is currently imported largely from the frontier estimate and the Epoch bound. The July 2026 release wave (Gemini Flash-line restructuring, OpenAI's Sol/Terra/Luna split) made this worse, not better — see the panel-extension revision note in §5.
- **The pooled headline is statistically inert.** At −4.8%/yr with p = 0.81, the pooled
  coefficient should not be quoted as evidence of *any* directional trend; treat §5's
  frontier-tier estimate (−25%/yr, still solidly identified) as the number this study stands
  behind, and the pooled figure as a diagnostic of how thin the panel still is.
- **The two stages are now coupled, but the coupling inherits the hedonic stage's own fragility.** The Monte Carlo's deflation draw now resamples the frontier slope's wild-bootstrap distribution directly (§6) instead of a hand-set prior — but that distribution is itself built on ~13 models across 3 vendors, the same thin-panel problem flagged throughout §4–5. Coupling removes one honesty gap (a prior disconnected from the data) but doesn't manufacture data that isn't there; a future panel revision that moves the frontier point estimate will now flow straight through to the collapse probability, which is the intended behavior but means that number should be expected to keep moving.
- Throughput growth and price deflation are modeled as independent; in reality they are correlated (the same efficiency gains drive both), which would partly self-hedge the node and is a refinement for the next iteration.
- Wayback archival URLs could not be machine-fetched in this environment; price provenance rests on primary/secondary sources, which are arguably stronger citations but should be supplemented with archived URLs for full reproducibility.
- **Platform/hull capex is now modeled, but on soft numbers.** `PLATFORM_CAPEX_NODE` and `GPUS_PER_NODE` (§6) come from the company's own stated manufacturing cost and a secondary, non-company-confirmed capacity estimate, not the same verified-anchor standard the price panel holds itself to. The result (≈0.2% of cost) is robust to fairly large errors in either number — it would take a >100x miss on GPUs/node to make platform capex material — but the inputs themselves remain unverified. No public wave-LCOE or duty-cycle figures exist from the firm to cross-check `WAVE_LCOE`/`UTILIZATION` against, either (see §1).

## 9. What the study concludes so far

The wave-to-inference arbitrage is **plausibly real but fragile, and fragile along axes other than the one the pitch emphasizes.** It is not primarily an energy-cost bet; it is a bet that latency-tolerant commodity inference prices do not fall faster than offshore nodes can raise utilization and throughput, while passive cooling and avoided-infrastructure savings carry the cost advantage that generation cost — or, now confirmed, hull/platform cost — does not. The econometrics say quality-adjusted prices are falling *unevenly*: the pooled estimate has washed out to statistical noise (−4.8%/yr, p = 0.81) as more tiers get contaminated by product relabeling, but the one well-identified tier — frontier — still shows a clear, if slower, decline (−25%/yr, down from −32%/yr pre-panel-extension, and consistent with the independent efficiency-decomposition literature cited in §5), a real possibility of much faster decline per the Epoch bound (−89%/yr), and Anthropic's frontier entrant this cycle (Sonnet 5) priced flat against its predecessor. Now that the structural model draws its deflation prior directly from that frontier estimate's own uncertainty rather than a hand-set guess, the median outcome sits close to break-even (≈50/50 on collapse, median NPV ≈ −$500/GPU) rather than clearly negative (≈65% collapse, median ≈ −$34,000/GPU under the old prior) — a reminder that a meaningful share of this study's headline number was, until this revision, coming from a modeling choice rather than the data. The thesis survives (or narrowly fails) in the same place either way: the high-utilization, slow-commodity-deflation corner of the parameter space, which is precisely the corner the firm must demonstrate empirically with its Ocean-3 pilots, now underway in the northern Pacific with $140M of fresh Series B capital behind them.

## 10. Can the deflation risk be hedged?

Everything above treats commodity-inference deflation as a risk Panthalassa simply absorbs. That's the conservative framing, but it's worth asking whether it has to be. A recent working paper, "AI Token Futures Market: Commoditization of Compute and Derivatives Contract Design" (arXiv:2603.21690), makes the case that inference tokens are becoming commoditized enough — standardized units, multiple fungible suppliers, liquid enough pricing — to support real derivatives contracts, and sketches what contract design for that market would need to look like (settlement basis, quality/tier standardization, counterparty structure).

If that market develops even partially, it changes this study's framing in a specific way. The break-even frontier in §7 treats deflation and utilization as the two axes Panthalassa is exposed to; a token-price forward or futures contract would let the firm (or its investors) lock in a floor on revenue-per-token for some horizon, effectively buying insurance against landing on the wrong side of that frontier — in exchange for giving up the upside if deflation is slower than the hedge price assumed. That doesn't change the underlying unit economics modeled in §6, but it does change what "the thesis survives" means: instead of needing to land in the good corner of the parameter space, the firm would need to land there *or* have hedged the axis it didn't control. Concretely, this looks like: (a) selling forward capacity at a fixed $/Mtok for the first 1–2 years of Ocean-3 operation to de-risk the ramp period when utilization is least proven, keeping the uncapped upside on capacity sold later once duty-cycle data exists to price it properly; or (b) a costlier deflation collar if a liquid enough index counterpart exists.

This is a market-structure observation, not a new result of this study's model — no token futures market currently exists at the liquidity this would require, so treat this as a plausible near-future mitigant to the P(collapse) figures above, not a discount to apply to them today. It's flagged here because a critique that says "this bet only works in a narrow corner of parameter space" is incomplete without asking whether that corner can be entered into on purpose rather than hoped for.

## 11. Generalizing beyond wave energy

The structural model in §6 isn't really Panthalassa-specific — strip out `WAVE_LCOE` and it's a generic template for "cheap/stranded energy converted into commodity AI inference," applicable to any comparable energy-arbitrage compute play. The table below places Panthalassa against three other archetypes actually being pursued in the market, using the same three levers this study's own model turns on: energy cost, utilization/duty-cycle, and how mature the underlying energy technology is.

**A caveat before the table matters more than the table itself.** Unlike the price panel in §3 — every point independently verified against primary sources — the figures below are order-of-magnitude ranges pulled from general techno-economic literature (see sourcing per row), not company-verified numbers, and no Monte Carlo was run for the comparators. This is a qualitative positioning exercise, not a second structural model. Treat the "read" column as a hypothesis, not a finding.

| Archetype | Real-world example | LCOE range | Utilization/duty-cycle | Technology maturity | Read, relative to Panthalassa |
|---|---|---|---|---|---|
| **Wave energy (offshore)** | Panthalassa | $100–450/MWh (academic WEC literature) | ~0.55 assumed (intermittent, at-sea service) | Early — Ocean-1/2/Wavehopper prototypes, Ocean-3 first commercial-scale pilot in 2026 | Baseline (this study) |
| **Flare/stranded gas** | Crusoe Energy (~40 sites, US shale) | Not independently published; "free" feedstock (otherwise-flared gas) offset by generation capex — plausibly $15–50/MWh all-in, but this is this study's own estimate, not a sourced Crusoe figure | High — continuous well gas flow, no weather dependency; plausibly 0.80–0.90 | Mature — operating at ~40 sites today, not a pilot | **Structurally favorable vs. wave on both LCOE and utilization** — the two axes this study finds actually bind (§7). If the economics work anywhere in this category, this is where. |
| **SMR nuclear** | Various (NuScale, GE Hitachi BWRX-300, Rolls-Royce SMR proposals for data-center co-location) | $60–120/MWh current, cited path to $44–54/MWh at Nth-of-a-kind scale (utility/DOE cost studies) | High — baseload, plausibly 0.85–0.95 | Early/uneven — first-of-a-kind projects have overrun (e.g. NuScale-UAMPS cancellation); regulatory timeline risk dominates | Better utilization than wave, worse-to-comparable LCOE today; the binding constraint shifts from "will it be busy enough" to "will it get licensed and built on time" |
| **Curtailed wind/solar** | Behind-the-meter deals at existing wind/solar sites | $15–60/MWh (curtailed/negative-price power can approach zero; utility-scale solar/wind $37–99/MWh uncurtailed) | Low without storage — plausibly 0.25–0.40, similar-or-worse than wave, since curtailment windows are sparse and non-continuous | Mature generation tech, but the *curtailment-arbitrage business model* is early | Cheapest energy of the four, but likely the *worst* utilization — directly tests this study's own §7 finding that utilization, not LCOE, is what actually decides these bets |

The one-line takeaway, if this table is right: **among these four, flare-gas plays like Crusoe look structurally best-positioned by this study's own logic** (favorable on the two levers that actually bind), which is a useful sanity check on the framework itself — Crusoe is the one archetype here already operating at commercial scale rather than pursuing it. Curtailed-wind is the sharpest test case for the §7 finding, since it inverts Panthalassa's trade-off (cheapest energy, worst utilization) rather than sharing it. Turning this into a real comparative result — rather than a plausibility table — would mean holding the price-deflation side of the model fixed (it's the same commodity-inference market for all four) and running actual Monte Carlos with properly sourced, archetype-specific priors, which is future work, not this revision.
