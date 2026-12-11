# tiny-steered-forecast

Amazon shipped Chronos-3 this week (Dec 4), and the part I keep thinking
about isn't the benchmark table — it's that you can steer the forecast
with a plain-English note. "Next Monday is Easter Monday." "Store closed
for renovation." The model folds that into the numbers.

Wanted to see how much of that trick survives when you strip it down to
almost nothing. So this is the smallest version I could build that still
has the interesting moving parts: a patch-based forecaster that predicts
all 14 horizon steps at once (no autoregressive rollout), a translator
that turns a note into structured event markers, quantile intervals you
can actually check for calibration, and a direct aggregate forecaster for
"total next two weeks" / "peak day" questions. Ridge regression and numpy
throughout. No Chronos weights, no LLM calls, no API keys.

The one design choice that matters: the note never touches the numbers.
It gets translated into markers — event type, start day, duration — and
the forecaster reads those markers the same way it reads day-of-week.
That's how Chronos-3 does it too (an LLM rewrites your note into template
statements, a frozen text encoder turns those into tokens, binary event
markers ride along on the time steps). My translator is a keyword parser,
which is the honest placeholder version of that LLM step. Same contract,
dumber implementation.

## Run it

```
pip install -r requirements.txt
python demo.py
pytest tests/ -q
```

`demo.py` prints every table below and writes `examples/forecast.svg` —
one series, four lines, so you can see what the note actually does to the
forecast. Full output is in `examples/demo-output.txt`.

## What I found

The data is synthetic on purpose: trend + weekly seasonality + noise,
with events dropped into the forecast horizon (a holiday dip at −30%, a
promo spike at +40%, a level shift at +25% from a new store opening).
History alone cannot know those are coming, which is the whole point of
the note. 500 train series, 300 test.

First, the steered model actually learns the event effects from the
markers, close to the truth I baked in:

```
holiday_dip    -0.374  (truth -0.357, factor 0.69 vs 0.70)
promo_spike    +0.344  (truth +0.336, factor 1.41 vs 1.40)
level_shift    +0.207  (truth +0.223, factor 1.23 vs 1.25)
```

Per-step MAE on the test set:

```
seasonal naive                          21.27   (event series 22.45)
patch ridge, no note                    18.04   (event series 20.09)
patch ridge, steered                    13.56   (event series 13.72)
reviser (simulated LLM edits numbers)   14.72   (event series 14.88)
```

The reviser row is a simulation, not a measurement: I modeled an LLM
that reads the same note and edits the forecast numbers directly —
right direction, eyeballed magnitude, and a 10% chance of inventing an
event that isn't there. It lands between no-note and steered, which
matches the shape of Amazon's own fev-text result (their translator
pipeline scored 59.1 vs 62.1 for a frontier model revising the forecast
itself — vendor numbers, and they say so). The translator path is also
the cheap one: ~60 output tokens of template statements vs ~800 tokens
of rewritten numbers you then have to validate. Amazon's arithmetic:
about $27 vs about $1,120 per 1,000 forecasts, roughly 12x faster. Even
if you discount their benchmarks, the interface argument holds on its
own — structured markers are auditable, free-form number edits are not.

The part that should make you nervous: a wrong note.

```
no note:             13.22
wrong note, full:    17.70
wrong note, conf .5: 14.63
```

On series with no event, feeding a fake "store closed" note at full
confidence hurts about as much as a correct note helps. Halving the
confidence (the marker column just gets scaled) recovers most of the
damage. If I were wiring this into anything real, the translator would
have to emit a confidence and the forecaster would shrink by it. Notes
are claims, not facts.

Intervals: my quantiles are the median shifted by train-residual
quantiles, which is crude, and the 80% interval covers 78.7% of actuals.
Close enough to be honest, and the coverage number is the point — a
forecast interval you haven't measured coverage on is decoration.

Aggregates were the surprise. Chronos-3 added a layer that forecasts the
horizon total or peak directly, claiming up to 30% lower error than
combining per-step forecasts. In my toy version:

```
total over 14 days, MAE:
  sum of per-step medians: 111.4
  sum of per-step means:   111.8
  direct aggregate model:  112.6
peak day, MAE:
  max of per-step medians: 18.2  (bias -13.9)
  direct aggregate model:  15.8  (bias -0.5)
```

For the total, direct only ties — per-step errors partly cancel in a
sum, and at this noise level the median-vs-mean gap is small. For the
peak it's not close. The max of medians is biased low by construction:
the real peak day is partly a lucky-noise day, and no single step's
median is trying to be it. If the business question is "what's our peak
load tomorrow," summing or maxing per-step forecasts is quietly the
wrong computation, and a direct model is the fix. That distinction —
aggregates help where the combination rule is nonlinear, not everywhere
— is the thing I'll remember from this build.

## Rough edges

The translator only understands three event kinds and a handful of
phrasings. It returns nothing for a note it can't parse, which I'd argue
is correct behavior, but a real version needs the LLM translator and,
more importantly, a way to score how much to trust each parsed event.

The forecaster is one ridge model with the horizon step as a feature.
It can't represent "this event interacts with the weekly pattern," and
the quantile bands are a constant shift, so they don't widen on event
days the way they should. A per-step quantile model would fix both.

Everything is trained on synthetic data from the same generator as the
test set. The learned event factors recovering the truth is a sanity
check on the pipeline, not evidence about real retail data. Real series
have event effects that drift, overlap, and depend on magnitude in ways
three marker columns won't capture.

## TODO

- Swap the keyword translator for a small local model with a strict
  output schema, and measure parse accuracy separately from forecast
  accuracy.
- Per-step quantile heads so intervals widen around events.
- Conformal recalibration on a rolling window instead of fixed residual
  quantiles.
- Run the actual Chronos-3 tiny (25M, CPU-friendly) on the same
  synthetic suite and compare steering behavior. That's the obvious
  next step and I ran out of evening.

Sources for the Chronos-3 claims above: Amazon's Chronos repo README and
model card (released Dec 4–6, 2026; five sizes 25M–1.5B, Apache 2.0,
32K context, 103 quantile levels), and Amazon Science's launch post via
secondary coverage. Benchmark and cost figures are Amazon's own
evaluations, not independently verified yet — read them that way.
