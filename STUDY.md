# Sink or Float: A Structural Survey of the Wave-to-Inference Arbitrage

*Working draft. First hull laid June 2026. Re-surveyed 21 July 2026 three times over: a
backfilled anchor, a full panel extension through the July release wave, and a structural
overhaul (platform capex, a coupled deflation prior, a hedging chapter, a comparator table).*

## 1. What kind of document this is

Panthalassa the company is not on trial here. It's pre-revenue, pre-deployment, and has
generated exactly zero rows of operational data to regress anything on — so there is nothing
about the *firm* to test. What's on the table is the **bet** the firm and its backers are
making: that cheap, stranded wave energy can be turned into saleable AI inference at a
margin that survives contact with reality. That bet collapses to one measurable quantity —
how fast the price of the inference Panthalassa would sell is falling — run through the
firm's own cost structure. So this is two studies stacked: a **price-measurement** problem
first (a hedonic index, in the jargon), whose output feeds a **structural unit-economics**
model second. Neither half is a causal or replication exercise. There's no treatment, no
control group, and so no endogeneity worry in the usual sense — the one thing that can
actually poison the measurement is mistaking a quality change for a price change, and the
hedonic spec below exists to guard against exactly that.

*Where the company itself stands, 21 July 2026 — context, not an input to the model.*
Panthalassa is still pre-revenue. It closed a $140M Series B in May 2026, Peter Thiel
leading, with John Doerr, Marc Benioff's TIME Ventures, Max Levchin's SciFi Ventures, Super
Micro Computer, Fortescue Ventures, and others riding along — money earmarked for a pilot
manufacturing plant near Portland, Oregon, and for getting Ocean-3 nodes in the water. Those
pilots are underway in the northern Pacific, on the same 2027 commercial-deployment clock
this study already assumed (`HORIZON_YR` starts 2027 in `src/config.py` — nothing to move
here). Two numbers from the company itself are new this revision: each node reportedly costs
**$1–1.5M to build**, logistics and maintenance not included (roughly 800 tonnes of
structural steel, 150 tonnes of specialist alloy, 200 tonnes of ballast), and a secondary,
non-company estimate puts **~5,000 GPUs** on board per node. Neither figure clears the bar
the price panel holds itself to, but both are in the model now — `PLATFORM_CAPEX_NODE` and
`GPUS_PER_NODE` in `config.py`, detailed in §6 — instead of sitting outside it as an asterisk.
What's still missing: Panthalassa has published no wave-LCOE or duty-cycle number of its own.
An outside critique (Latitude Media, quoting climate-tech analyst Michael Barnard) flags the
identical gap independently. So `WAVE_LCOE` and `UTILIZATION` in §6 are still literature
ranges, not company numbers — this revision narrows one gap, not both.

## 2. Naming the thing being measured

"The deflation rate" isn't a well-posed question until you say the rate of *what*. Four
candidates were on the table: (i) a quality-adjusted index across the whole market, (ii) the
path of the iso-quality frontier specifically, (iii) the price path of whichever tier
Panthalassa actually competes in, or (iv) cost per unit of useful work regardless of tier.

What settles it is what Panthalassa is actually selling. Independent technical and trade
reporting converges on the same picture: **latency-tolerant commodity inference** —
batch model evaluation, video processing, embeddings precompute, offline content generation,
agentic pipelines that can wait 50–150ms and don't care where the silicon physically sits.
Small input, heavy compute, small output. It is explicitly not chasing sub-5ms real-time
serving (ad auctions, trading, voice, AR/VR), and it is not a training platform. Its edge, if
it has one, is energy cost plus passive seawater cooling — which only matters in a segment
where compute is energy-bound and the buyer is cheap and patient.

That makes Panthalassa a **price-taker in commodity inference capacity**, not a merchant of
any one model's list price. So the estimand that actually matters is a cross of (iii) and
(iv):

> **The quality-adjusted price of commodity, latency-tolerant inference — the cost of a unit
> of useful work in the segment Panthalassa actually serves.**

A price-taker has to track the quality-adjusted commodity price specifically, because buyers
route to whatever clears their task cheapest, not to a fixed SKU. Two things fall out of
that: the dependent variable in the regression below is a quality-adjusted price, not a raw
list price; and because batch pricing has stayed a roughly constant ~50% multiple of
on-demand pricing across the whole period, the *rate* of decline barely depends on whether you
measure it on batch or on-demand — a constant multiplier moves the level, not the slope of
the log. So the on-demand anchors this study actually has can identify the rate, even though
the structural model downstream prices the batch level Panthalassa would realistically sell
at.

## 3. The anchor panel

Twenty-five model-by-date price observations, running 2023-03-14 through 2026-07-21, across
twenty-two distinct models from OpenAI, Anthropic, and Google, spanning frontier, mid, and
small tiers. Every point is a documented launch price or a documented step-change, checked
against a primary source or cross-checked across several secondary ones — vendor
announcements, official pricing pages, archival snapshots where they exist. Prices convert to
a single blended figure per million tokens, `p_blend = w·p_out + (1−w)·p_in`, with `w` set to
Panthalassa's expected output share (base case 0.30, sensitivity reported where it bites).
Tier is carried through as an ordinal capability control.

## 4. What could break the identification, and the fix for each

- **Uneven deflation across tiers**, including the small tier rising in raw dollar terms:
  handled by conditioning on capability instead of pooling blind. A raw index confounds price
  with quality; conditioning splits them apart. The spec: `ln(p_blend) = α + γ·t + tier FE
  (+ tier×t)`. γ is the quality-adjusted rate; the tier interaction gives per-tier slopes.
- **Survivorship** — entry, exit, deprecation: a matched-model index quietly drops the cheap
  newcomers and the expensive has-beens, which is exactly where the price action lives. This
  hedonic runs on the full unbalanced panel instead, so dead models and newborn ones both get
  a vote.
- **New tiers showing up** (the new-goods problem): a matched index reads zero decline when a
  cheaper tier launches, even though real welfare-relevant prices just fell. The hedonic only
  partly catches this through its characteristics; the structural model treats "a new,
  cheaper tier appeared" as a separate deflation mechanism from "an existing product got
  repriced," rather than conflating the two.
- **Not enough clusters** — three vendors is thin ground for clustering, and twenty-two
  models is borderline. Inference here leans on model-clustered standard errors plus a wild
  cluster bootstrap (Rademacher weights, 2,000 replications). Those errors come out wide, and
  that's the honest answer, not a defect — the structural stage downstream wants a
  *distribution* for the deflation parameter, not a false-precision point guess.
- **The assumption doing the real work — that capability is measured correctly.**
  Quality-adjusted deflation is only as good as the quality control underneath it. External
  composite scores (Artificial Analysis, for one) were recalibrated mid-panel (v4.0), so
  scores from different years aren't strictly comparable — which is itself a version of the
  same problem. The main specification sidesteps recalibration risk by using tier as an
  ordinal control: transparent, doesn't need a saturating scale, and uses every data point.
  What has to be true for that to work: conditional on tier, *when* a model was observed is
  uncorrelated with unobserved quality drift inside that tier. This is a measurement study,
  so that assumption is the whole weight-bearing wall.

## 5. What the regression says

| Quantity | Estimate |
|---|---|
| Pooled quality-adjusted deflation (tier FE) | **−4.8% / yr** |
| — wild-bootstrap 95% interval | **−34% to +39% / yr** |
| — clustered p-value on t | 0.81 — no different from zero |
| Frontier-tier slope (the well-identified one) | **−25% / yr** |
| Mid-tier slope | **+606% / yr — don't use this, see below** |
| Small-tier slope | **+46% / yr — don't use this either** |
| External check (Epoch fixed-benchmark, 2021–24) | **−89% / yr** |
| R² | 0.49 |

*(The 17.0 / 0.39 / 32 / 239 figures that show up in the note below belong to the morning-of
revision, one panel extension before this one. Left in for the paper trail, not because
they're current.)*

**First revision, 21 July, before breakfast.** The panel had been running on 17 anchors, not
18 — a Gemini 2.5 Flash row sat in the source workbook the whole time, deliberately left
blank because nobody wanted to guess at it, and so it never made it into the CSV the
estimator actually reads. It's filled now, at the on-demand list price ($0.30 / $2.50 per
Mtok), and the model re-run. What changed: pooled deflation eased from −22.8%/yr to
−17.0%/yr, and the clustered p-value climbed from 0.23 to 0.39. A single observation moving
the headline by six points is itself the finding — this panel is too thin to support a sharp
pooled number, which is an argument *for* carrying a distribution into the structural stage,
not against it. The frontier slope didn't move (−32%/yr, still the best-identified number
here) because it's carried by a dense run of contrasts that one new row doesn't touch. The
mid tier, on the other hand, went from merely under-identified to actively wrong: with two
anchors — Gemini 2.0 Flash at $0.10/$0.40 in Feb 2025, 2.5 Flash at $0.30/$2.50 in June 2026
— the fitted slope reads **+239%/yr**. That's not a price increase, it's a product change
wearing a price increase's clothes: 2.5 Flash bills its internal reasoning tokens at the
output rate, so the thing behind the "mid" label quietly changed shape and the 30%
output-weighted blend jumps accordingly. This is precisely the capability-measurement problem
named in §4, showing up live in the data. Two points cannot tell a price change from a
product change apart. The mid-tier number stays benched until the monthly fill exists.

*A note on the level, not just the slope.* The 2026-06-05 anchor itself isn't cleanly
pinned down. Google raised 2.5 Flash pricing on 2026-07-02 without publishing what it had
been charging before; some trackers say $0.15/$1.25 for the pre-raise window, but that
figure is also exactly the batch rate (half of on-demand), so secondary sources can't tell
the two apart. Re-run at $0.15/$1.25 and pooled deflation comes out to −19.1%/yr (versus
−17.0%) with a mid-tier slope of +101% (versus +239%) — the frontier slope doesn't budge
from −32%. Either way the reading is the same. Settling it for good needs an archived
snapshot of the pricing page dated on or before 2026-06-05.

**Second revision, same day, after the July release wave landed.** Seven more verified
anchors went in: Gemini 3.1 Pro (a 2026-02-19 backfill, $2/$12, frontier), Claude Sonnet 5
(2026-06-30, standard pricing $3/$15 once the introductory window ends — the $2/$10 figure
everyone's citing is a promotion through 2026-08-31 and isn't used here), the GPT-5.6 family
at general availability (2026-07-09: Sol at $5/$30 frontier, Terra at $2.50/$15 mid, Luna at
$1/$6 small), and Google's Flash-line reshuffle (2026-07-21: 3.6 Flash at $1.50/$7.50 mid,
3.5 Flash-Lite at $0.30/$2.50 small — Flash-Lite quietly inherits the exact price point 2.5
Flash used to hold). What that did:

- **Pooled deflation drifted further, to −4.8%/yr, and is now not distinguishable from zero
  under any reasonable standard** (clustered p = 0.81, bootstrap interval −34% to +39%).
  Part of what's driving it: Claude Sonnet 5's standard price is flat against Sonnet 4.6 —
  $3/$15 either way. The frontier's fastest-falling incumbent simply stopped falling this
  cycle.
- **The frontier slope eased but held its sign: −25%/yr, down from −32%.** Still the
  best-identified number in the panel, still the one the structural model should lean its
  weight on. It moved because GPT-5.6 Sol re-priced the top of the frontier upward at the
  same time Luna and Terra undercut the middle — dispersion widening within the tier, not a
  reversal of the trend.
- **Mid and small are both now misleading, for the same reason as before, just doubled.**
  Google moved "Flash" up to $1.50/$7.50–9 and let a new "Flash-Lite" name claim the old
  $0.30/$2.50 slot; OpenAI simultaneously replaced its old two-way split with a three-way
  Sol/Terra/Luna lineup that didn't exist at the earlier anchor dates. Two points per tier
  can't distinguish a genuine repricing from a relabeled product — the same
  capability-measurement threat from §4, now showing up twice. Don't read the mid figure
  (+606%/yr) or the small one (+46%/yr) as trends. It's the same under-identification problem
  as the last revision, just with more data feeding it; what actually fixes it is a real
  matched-product monthly series per tier, not another round of launch-day snapshots.
- The shape of the finding hasn't changed: the frontier — the only tier that's actually
  identified — keeps deflating at roughly a tenth of the rate the Epoch fixed-benchmark bound
  implies (−25% against −89%/yr), which sharpens rather than resolves the tension the
  structural model exists to explore.

*How this squares with the wider efficiency literature.* This panel's frontier number isn't
an outlier against independent work. Epoch AI's own iso-performance analysis — price to clear
a fixed capability bar, tracked across GPQA-Diamond, MMLU, MATH-500, HumanEval, and Chatbot
Arena — finds declines ranging from 9× to 900× a year depending which milestone you pick; the
Epoch figure used here for triangulation (−89%/yr) sits at the slow end of that range on
purpose, since it's built off one frontier benchmark rather than the whole spread. Closer to
home: "The Price of Progress" (arXiv:2511.23455, Nov 2025) prices a fixed capability level
across knowledge, reasoning, math, and coding tasks and finds a **5–10× annual decline**,
split roughly into 3×/yr from algorithmic efficiency plus hardware and margin-compression
effects on top — but it also flags a **countervailing 3–18×/yr rise in raw frontier list
prices**, because the top of the market keeps getting bigger and more reasoning-heavy even as
price-per-capability keeps falling. That's exactly the shape of what's in this panel: GPT-5.6
Sol pushing the frontier's *list* price up this cycle while the quality-adjusted frontier
slope stays negative underneath it. The two studies aren't measuring the same object — theirs
holds capability fixed and asks what it costs, this one holds tier fixed and asks what the
price does — but they land on the same mechanism: raw list-price trends and quality-adjusted
trends can point in opposite directions in the same underlying data. Which is the entire
reason to run a hedonic instead of just plotting sticker prices.

![Price by tier](fig1_price_by_tier.png)

## 6. The structural model: does one GPU pay for itself

A per-GPU unit-economics model over a five-year operating life starting 2027, discounted at
12%. Revenue per token deflates at the sampled commodity rate; throughput per GPU grows with
efficiency gains; cost is amortized GPU capex, plus platform/hull capex, plus marine upkeep,
plus wave energy. The priors:

- **Wave LCOE**: triangular($100, $200, $450)/MWh — the academic 2020–2025 range, and worth
  restating plainly: this is *above* solar or wind at $25–50/MWh.
- **Energy per output token**: lognormal, centered around 5×10⁻⁴ Wh/token (Epoch).
- **GPU capex**: ≈$44k/GPU (an 8×H100 node runs about $350k); depreciated over 2–5 years;
  marine O&M running 10–40% of capex annually.
- **Platform/hull capex** (new this pass): triangular($1.0M, $1.25M, $1.5M) per node, divided
  by triangular(4,000, 5,000, 6,000) GPUs per node — Panthalassa's own stated manufacturing
  cost, allocated down to the GPU and amortized on the same schedule as the compute hardware
  (`PLATFORM_CAPEX_NODE`, `GPUS_PER_NODE` in `config.py`).
- **Utilization** (duty cycle): centered around 0.55 — wave intermittency, service downtime,
  and however much of the workload actually fills the gaps.
- **PUE**: 1.03–1.25. Passive seawater cooling is the one place this thesis has an
  unambiguous, real edge over roughly 1.4 on land.
- **Commodity price deflation**: **coupled to the hedonic stage now** — see below, in place
  of the hand-set number this used to run on.

**Wiring the two stages together.** Until this revision, the deflation draw came from a
hand-set prior (`DEFLATION_MULT`, centered around −35%/yr) picked to triangulate the frontier
regression and the Epoch bound — but disconnected from the regression's actual output, which
every earlier revision flagged and none fixed. That gap closes here. `wild_bootstrap_t` in
`src/analysis.py` now also refits the frontier interaction term under each of the 2,000 wild
bootstrap resamples, which produces an empirical distribution for the frontier slope — a 95%
range of **−45% to +1%/yr**, tighter and more negative-skewed than the old hand-set guess.
The Monte Carlo now draws its annual price-retention multiplier straight from that
distribution (a bootstrap of the bootstrap, with a small ±3% jitter mixed in so the draws
aren't limited to 2,000 discrete values) instead of from `DEFLATION_MULT`. That constant
stays in `config.py` as a fallback for standalone or interactive use — the Streamlit app's
manual slider deliberately keeps the old, wider hand-set range open for exploration, and
explains on-screen why it and this document can land on different odds at the same setting.

**Results, base case, deflation now data-coupled:**

| Quantity | Value |
|---|---|
| P(NPV per GPU < 0) over 5 years | **≈ 50%** (was ≈65% under the old hand-set prior) |
| Median NPV per GPU | **≈ −$80** (essentially break-even; was ≈ −$34,000) |
| Energy's share of node cost (median) | **≈ 21%** |
| Platform/hull's share of node cost (median) | **≈ 0.2%** — confirms the worry raised in §1, but shows it's small once spread across ~5,000 GPUs a node |

That swing from 65% to 50% isn't noise; it's the direct, mechanical result of wiring the
stages together. The old hand-set prior, mean −35%/yr, turns out to have been meaningfully
gloomier than what the frontier data itself supports — a point estimate of −25%/yr, sitting
inside a tighter distribution besides. **This is the single largest thing any change in this
revision did to the headline number**, and that should discount how much weight the exact
65%-versus-50% figure carries either way: the model is visibly sensitive to a modeling
choice — hand-set prior or data-resampled one — that has nothing whatsoever to do with
Panthalassa's actual prospects. Read both numbers as "roughly even odds," not as competing
point forecasts.

![NPV distribution](fig2_npv_distribution.png)

## 7. The finding that runs against the pitch

**Wave energy cost is not what sinks or floats this. Price deflation and utilization are.**
Energy comes to only about 21% of node cost even after paying the wave-LCOE premium, because
GPU capital amortization swamps everything else in inference economics — and the platform
capex that actually catches the waves is smaller again, roughly 0.2%, once Panthalassa's own
$1–1.5M-per-node figure gets divided across an estimated 5,000 chips. Two things follow:

1. The *energy* half of Panthalassa's pitch is weak on its own terms — wave LCOE, at
   $100–450/MWh, runs several times solar or wind. Whatever edge exists here isn't cheap
   generation; it's passive cooling (a genuine PUE advantage), avoided transmission and land
   and interconnect costs, and access to capacity in places grid scarcity and permitting
   would otherwise block. The case has to be built on those margins, not on $/MWh.
2. Because capex per token dominates the equation, the whole model turns on the race between
   **price deflation**, which erodes revenue per token, and **throughput growth times
   utilization**, which erodes cost per token. The break-even map below makes that explicit:
   run the machines hot and the business survives fairly brutal price declines; let duty
   cycle drop under about 40% — plausible enough given wave intermittency and repairs done at
   sea — and even mild deflation is enough to sink it.

![Break-even frontier](fig3_collapse_frontier.png)

## 8. Where this could still be wrong

- The ≈50% collapse odds (≈65% before the stages were wired together, §6) are still a
  function of whatever priors went in; their job is to locate the central case, not forecast
  it. What holds up regardless of the exact prior is the *shape* — the structure, the
  break-even map. That the headline number itself moved 15 points on a purely methodological
  change (hand-set prior versus data-coupled one) is a reason to trust it *less*, not more.
- Mid- and small-tier deflation stay under-identified until the monthly fill exists; the
  commodity rate this study actually uses is imported mostly from the frontier estimate and
  the Epoch bound. The July 2026 release wave — Google's Flash reshuffle, OpenAI's
  Sol/Terra/Luna split — made this worse, not better; see §5.
- **The pooled headline carries no signal.** At −4.8%/yr with p = 0.81, the pooled
  coefficient shouldn't be cited as evidence of *any* direction. The number this study
  actually stands behind is the frontier-tier slope (−25%/yr, §5); treat the pooled figure as
  a gauge of how thin the panel still is, nothing more.
- **Coupling the stages didn't manufacture data that isn't there.** The Monte Carlo's
  deflation draw now resamples the frontier slope's own bootstrap distribution directly (§6)
  rather than pulling from a disconnected hand-set prior — but that bootstrap distribution is
  still built on twenty-two models across three vendors, the same thin-panel problem running
  through §4–§5. What coupling buys is honesty, not precision: a future panel revision that
  moves the frontier point estimate will now flow straight through to the collapse
  probability. That's the intended behavior, and it means this number should be expected to
  keep moving.
- Throughput growth and price deflation are modeled as independent, when in reality the same
  efficiency gains likely drive both — which would partly self-hedge the node. Left for the
  next pass.
- Archival snapshots couldn't be machine-fetched in this environment, so provenance for the
  panel rests on primary and secondary sources rather than Wayback URLs. Those are arguably
  stronger citations on their own, but archived links would still help reproducibility.
- **Platform/hull capex is modeled now, on soft ground.** `PLATFORM_CAPEX_NODE` and
  `GPUS_PER_NODE` (§6) come from the company's own stated manufacturing cost and a secondary,
  non-company-confirmed capacity guess — not the verified-anchor standard the price panel
  holds itself to. The result (≈0.2% of cost) is robust to fairly large errors in either
  input — it would take more than a 100× miss on GPUs-per-node to make platform capex matter
  at all — but the inputs themselves are still unverified. No public wave-LCOE or duty-cycle
  figures exist from the firm to check `WAVE_LCOE` or `UTILIZATION` against either (§1).

## 9. Where this leaves things

The wave-to-inference arbitrage reads as **plausibly real, and fragile — but fragile along a
different axis than the one the pitch leans on.** It isn't primarily a bet on cheap energy;
it's a bet that latency-tolerant commodity inference prices won't fall faster than offshore
nodes can lift utilization and throughput, with passive cooling and avoided infrastructure
carrying the cost advantage that generation cost, or now confirmed, hull cost, does not. The
econometrics say quality-adjusted prices are falling *unevenly*: the pooled estimate has
washed out into statistical noise (−4.8%/yr, p = 0.81) as more tiers get caught up in product
relabeling, while the one tier that's actually identified — frontier — still shows a clear,
if slower, decline (−25%/yr, down from −32% pre-extension, and consistent with the
independent efficiency literature cited in §5), a real chance of much faster decline per the
Epoch bound (−89%/yr), and this cycle's frontier entrant from Anthropic priced flat against
its predecessor. Now that the structural model draws its deflation prior from the frontier
estimate's own uncertainty rather than a hand-picked guess, the median outcome sits close to
break-even — roughly even odds on collapse, median NPV around −$80/GPU — rather than clearly
underwater, as the ≈65% collapse odds and −$34,000 median implied under the old prior. Worth
sitting with: a meaningful share of this study's headline number was, until this revision,
coming from a modeling choice rather than the data underneath it. Either way, the thesis
survives or narrowly fails in the same place: the high-utilization, slow-deflation corner of
the parameter space — precisely the corner the firm now has to demonstrate for real, with
Ocean-3 pilots in the water in the northern Pacific and $140M of fresh Series B capital behind
them.

## 10. Is the deflation risk actually hedgeable

Everything above treats commodity-inference deflation as a risk Panthalassa simply eats.
That's the conservative framing, and it's worth asking whether it has to be the only one. A
recent working paper, "AI Token Futures Market: Commoditization of Compute and Derivatives
Contract Design" (arXiv:2603.21690), argues that inference tokens are getting commoditized
enough — standardized units, several fungible suppliers, pricing liquid enough to matter — to
support real derivatives, and sketches what a contract for that would need: a settlement
basis, a way to standardize quality and tier, a counterparty structure that holds up.

If a market like that develops even partway, it reframes the exposure this study has been
modeling. The break-even map in §7 treats deflation and utilization as the two axes
Panthalassa is riding; a token-price forward or future would let the firm — or its
investors — lock in a floor on revenue per token over some horizon, effectively buying
insurance against landing on the wrong side of that map, at the cost of giving up the upside
if deflation turns out slower than the hedge assumed. That doesn't touch the unit economics
modeled in §6. What it changes is what "the thesis survives" actually requires: not that the
firm land in the good corner of the parameter space, but that it land there *or* have hedged
the axis it doesn't control. In practice that could mean selling forward capacity at a fixed
$/Mtok for the first year or two of Ocean-3 operation — de-risking exactly the ramp period
when utilization is least proven — while keeping uncapped upside on capacity sold later, once
real duty-cycle data exists to price it properly. A deflation collar is the pricier cousin of
the same idea, if a liquid enough index counterpart ever exists to write one against.

This belongs in the essay as a market-structure observation, not a result of the model — no
token futures market currently trades at the liquidity this would require, so treat it as a
plausible near-future mitigant to the collapse odds above, not a discount to apply to them
today. It earns its place here because a critique that says "this bet only pencils out in a
narrow corner of the parameter space" is incomplete if it doesn't ask whether that corner can
be entered on purpose, rather than just hoped for.

## 11. Does the framework travel beyond wave energy

Strip `WAVE_LCOE` out of the structural model in §6 and what's left is a generic template for
"cheap or stranded energy converted into commodity AI inference" — one that should apply to
any comparable energy-arbitrage compute play, not just this one. The table below sets
Panthalassa against three other archetypes actually being pursued right now, scored on the
same three levers this study's own model turns on: energy cost, utilization, and how mature
the underlying energy technology actually is.

**The caveat matters more than the table.** Unlike the price panel in §3, where every point
is independently verified against a primary source, the figures below are order-of-magnitude
ranges pulled from general techno-economic literature — not company-confirmed numbers — and
no Monte Carlo was run for any comparator. This is a positioning exercise, not a second
structural model. Read the last column as a hypothesis, not a finding.

| Archetype | Real-world example | LCOE range | Utilization / duty cycle | Technology maturity | Read, against Panthalassa |
|---|---|---|---|---|---|
| **Wave energy (offshore)** | Panthalassa | $100–450/MWh (academic WEC literature) | ~0.55 assumed — intermittent, serviced at sea | Early — Ocean-1/2/Wavehopper prototypes behind it, Ocean-3 is the first commercial-scale pilot | Baseline, this study |
| **Flare / stranded gas** | Crusoe Energy, ~40 sites across US shale | Not independently published; feedstock is effectively free (otherwise-flared gas), offset by generation capex — plausibly $15–50/MWh all-in, but that's this study's own estimate, not a sourced Crusoe number | High — continuous well flow, no weather dependency; plausibly 0.80–0.90 | Mature — running at scale today, not piloting | **Structurally ahead of wave on both axes that actually bind (§7).** If this category works anywhere, it's here. |
| **SMR nuclear** | NuScale, GE Hitachi BWRX-300, Rolls-Royce SMR proposals for data-center co-location | $60–120/MWh today; a cited path to $44–54/MWh at nth-of-a-kind scale (utility and DOE cost studies) | High — baseload, plausibly 0.85–0.95 | Early and uneven — first-of-a-kind overruns (the NuScale–UAMPS cancellation, for one); regulatory timeline is the real risk | Better utilization than wave, LCOE worse-to-comparable today; the constraint shifts from "will it stay busy" to "will it get licensed and built on schedule" |
| **Curtailed wind / solar** | Behind-the-meter deals at existing wind and solar sites | $15–60/MWh (curtailed or negative-price power can approach zero; utility-scale uncurtailed runs $37–99/MWh) | Low without storage — plausibly 0.25–0.40, on par with or worse than wave, since curtailment windows are sparse and don't line up with demand | Mature generation technology; the curtailment-arbitrage *business model* built on top of it is early | Cheapest energy of the four, likely the worst utilization — the sharpest live test of this study's own §7 claim that utilization, not LCOE, is what actually decides these bets |

If this table holds up, the one-line read is: **flare-gas plays like Crusoe look
structurally best-positioned by this study's own logic** — favorable on both levers that
actually bind — which is a useful sanity check on the framework, since Crusoe is the one
archetype here already running at commercial scale rather than chasing it. Curtailed wind is
the sharpest test case for §7's claim, because it inverts Panthalassa's own trade-off
(cheapest energy, worst utilization) instead of sharing it. Turning this from a plausibility
table into an actual comparative result would mean holding the price-deflation side fixed
across all four — it's the same commodity-inference market either way — and running real
Monte Carlos on properly sourced, archetype-specific priors. That's future work, not this
revision.
