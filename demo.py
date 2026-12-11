"""Run the whole comparison and print the tables that land in the README.

    python demo.py

Writes examples/demo-output.txt and examples/forecast.svg (one series,
four forecasts, so you can see what steering actually does to the line).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forecast import (
    HORIZON,
    AggregateForecaster,
    Event,
    Forecaster,
    interval_coverage,
    mae,
    make_dataset,
    make_series,
    note_for_event,
    pinball,
    reviser_forecast,
    seasonal_naive,
    translate_note,
)

OUT = Path(__file__).parent / "examples"
OUT.mkdir(exist_ok=True)


def score(preds: list[np.ndarray], data) -> float:
    return float(np.mean([mae(p, s.future) for p, s in zip(preds, data)]))


def main() -> None:
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text)
        lines.append(text)

    train = make_dataset(500, seed=7)
    test = make_dataset(300, seed=99)
    with_events = [s for s in test if s.events]
    without_events = [s for s in test if not s.events]

    plain = Forecaster(steered=False).fit(train)
    steered = Forecaster(steered=True).fit(train)

    # what did the steered model actually learn for each marker?
    say("learned event effects (log space, truth in brackets):")
    truth = {"holiday_dip": np.log(0.70), "promo_spike": np.log(1.40), "level_shift": np.log(1.25)}
    # marker columns are the last three features
    for i, kind in enumerate(truth):
        w = steered.w[-3 + i]
        say(f"  {kind:14s} {w:+.3f}  (truth {truth[kind]:+.3f}, factor {np.exp(w):.2f} vs {np.exp(truth[kind]):.2f})")
    say()

    def preds(model: Forecaster, data, events_fn=None):
        return [model.predict(s, events=events_fn(s) if events_fn else None)[0.5] for s in data]

    rng = np.random.default_rng(3)

    say("== per-step MAE, lower is better ==")
    rows = [
        ("seasonal naive", [seasonal_naive(s) for s in test],
         [seasonal_naive(s) for s in with_events]),
        ("patch ridge, no note", preds(plain, test), preds(plain, with_events)),
        ("patch ridge, steered", preds(steered, test), preds(steered, with_events)),
        ("reviser (simulated LLM edits numbers)",
         [reviser_forecast(p, s, rng) for p, s in zip(preds(plain, test), test)],
         [reviser_forecast(p, s, rng) for p, s in zip(preds(plain, with_events), with_events)]),
    ]
    say(f"{'model':42s} {'all':>8s} {'event series':>13s}")
    for name, all_p, ev_p in rows:
        say(f"{name:42s} {score(all_p, test):8.2f} {score(ev_p, with_events):13.2f}")
    say(f"(test: {len(test)} series, {len(with_events)} with a horizon event, "
        f"{len(without_events)} without)")
    say()

    # steering through the translator: note text in, markers out. the model
    # never sees the ground-truth event list on this path.
    say("== steering via translated notes (the realistic path) ==")
    via_note = []
    parse_ok = 0
    for s in test:
        notes = [note_for_event(ev) for ev in s.events]
        markers: list[Event] = []
        for n in notes:
            markers.extend(translate_note(n, s.dow0))
        if len(markers) == len(s.events) and all(
            m.kind == e.kind and m.start == e.start for m, e in zip(markers, s.events)
        ):
            parse_ok += 1
        via_note.append(steered.predict(s, events=markers)[0.5])
    say(f"notes parsed back to the exact markers: {parse_ok}/{len(test)} series")
    say(f"MAE steered via note: {score(via_note, test):.2f}   "
        f"(vs {score(preds(steered, test), test):.2f} with ground-truth markers)")
    say("sample notes:")
    for s in with_events[:3]:
        say(f"  {note_for_event(s.events[0])!r} -> {translate_note(note_for_event(s.events[0]), s.dow0)}")
    say()

    # when the note is wrong. this is the part that should make you nervous.
    say("== wrong-note robustness (no-event series, fake holiday note) ==")
    fake = [Event("holiday_dip", 3, 3)]
    fake_shrunk = [Event("holiday_dip", 3, 3, confidence=0.5)]
    base_mae = score(preds(steered, without_events), without_events)
    wrong_mae = score([steered.predict(s, events=fake)[0.5] for s in without_events], without_events)
    shrunk_mae = score([steered.predict(s, events=fake_shrunk)[0.5] for s in without_events], without_events)
    say(f"  no note:            {base_mae:.2f}")
    say(f"  wrong note, full:   {wrong_mae:.2f}")
    say(f"  wrong note, conf .5:{shrunk_mae:6.2f}")
    say("  a confident wrong note hurts about as much as a right note helps.")
    say("  confidence shrinkage is the cheap seatbelt.")
    say()

    # calibration: are the intervals honest?
    say("== interval calibration (steered model, 80% interval = q10..q90) ==")
    lo = np.concatenate([steered.predict(s)[0.1] for s in test])
    hi = np.concatenate([steered.predict(s)[0.9] for s in test])
    act = np.concatenate([s.future for s in test])
    cov = interval_coverage(lo, hi, act)
    say(f"  empirical coverage: {cov:.3f}  (nominal 0.800)")
    for q in (0.1, 0.5, 0.9):
        pq = np.concatenate([steered.predict(s, quantiles=(q,))[q] for s in test])
        say(f"  pinball q{int(q*100):02d}: {pinball(pq, act, q):.3f}")
    say()

    # aggregates: forecast the total directly vs adding up the steps
    say("== horizon aggregates: direct vs sum-of-steps ==")
    agg_sum = AggregateForecaster("sum", steered=True).fit(train)
    agg_max = AggregateForecaster("max", steered=True).fit(train)
    true_sum = np.array([s.future.sum() for s in test])
    true_max = np.array([s.future.max() for s in test])
    med = preds(steered, test)
    sum_of_medians = np.array([p.sum() for p in med])
    # the cheap fix for a total: sum per-step *means*, not medians.
    # mean = median * exp(sigma^2 / 2) for lognormal-ish residuals.
    sum_of_means = sum_of_medians * np.exp(steered.resid_std**2 / 2)
    max_of_medians = np.array([p.max() for p in med])
    direct_sum = np.array([agg_sum.predict(s) for s in test])
    direct_max = np.array([agg_max.predict(s) for s in test])
    say(f"  total over {HORIZON} days, MAE:")
    say(f"    sum of per-step medians: {mae(sum_of_medians, true_sum):.1f}  "
        f"(mean bias {np.mean(sum_of_medians - true_sum):+.1f})")
    say(f"    sum of per-step means:   {mae(sum_of_means, true_sum):.1f}  "
        f"(mean bias {np.mean(sum_of_means - true_sum):+.1f})")
    say(f"    direct aggregate model:  {mae(direct_sum, true_sum):.1f}  "
        f"(mean bias {np.mean(direct_sum - true_sum):+.1f})")
    say(f"  peak day, MAE:")
    say(f"    max of per-step medians: {mae(max_of_medians, true_max):.1f}  "
        f"(mean bias {np.mean(max_of_medians - true_max):+.1f})")
    say(f"    direct aggregate model:  {mae(direct_max, true_max):.1f}  "
        f"(mean bias {np.mean(direct_max - true_max):+.1f})")
    say("  honest split: for the total, the direct model only ties the cheap")
    say("  fixes — per-step errors partly cancel in a sum, and at this noise")
    say("  level the median-vs-mean gap is small. for the peak it's not close:")
    say("  the max of medians is biased low by construction (the real peak is")
    say("  a lucky-noise day, and no single step's median is trying to be it),")
    say("  and only the direct model fixes that.")
    say()

    # cost sketch, in tokens, for the translator-vs-reviser argument
    say("== cost sketch (tokens per forecast, illustrative) ==")
    say("  translator path: ~60 tokens out (template statements), forecaster local")
    say("  reviser path:    ~800 tokens out (rewritten numbers + rationale), plus")
    say("                   you now have to validate free-form numbers")
    say("  Chronos-3's own numbers (vendor-reported): ~$27 vs ~$1,120 per 1,000")
    say("  forecasts, ~12x faster, 2-3 skill points behind the full reviser.")
    say()

    # one picture
    rng_pic = np.random.default_rng(11)
    pic = make_series(rng_pic, force_event="holiday_dip")
    note = note_for_event(pic.events[0])
    markers = translate_note(note, pic.dow0)
    q = steered.predict(pic, events=markers, quantiles=(0.1, 0.5, 0.9))
    plain_pred = plain.predict(pic)[0.5]
    say(f"picture series: note = {note!r}")
    say(f"  MAE plain {mae(plain_pred, pic.future):.2f} vs steered {mae(q[0.5], pic.future):.2f}")
    _write_svg(pic, q, plain_pred)
    say("wrote examples/forecast.svg")

    (OUT / "demo-output.txt").write_text("\n".join(lines) + "\n")


def _write_svg(s, q, plain_pred) -> None:
    hist = s.history[-28:]
    xs = list(range(len(hist) + HORIZON))
    series = {
        "history": (list(range(len(hist))), hist, "#888"),
        "actual": (list(range(len(hist), len(hist) + HORIZON)), s.future, "#111"),
        "steered": (list(range(len(hist), len(hist) + HORIZON)), q[0.5], "#2563eb"),
        "no note": (list(range(len(hist), len(hist) + HORIZON)), plain_pred, "#dc2626"),
    }
    all_y = np.concatenate([np.array(v[1], dtype=float) for v in series.values()] + [q[0.9], q[0.1]])
    lo_y, hi_y = float(all_y.min()) * 0.92, float(all_y.max()) * 1.08
    W, H, pad = 720, 300, 36

    def X(x): return pad + x / max(xs) * (W - 2 * pad)
    def Y(y): return H - pad - (y - lo_y) / (hi_y - lo_y) * (H - 2 * pad)

    def poly(xv, yv, color, width=2, dash=""):
        pts = " ".join(f"{X(x):.1f},{Y(float(y)):.1f}" for x, y in zip(xv, yv))
        return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" {dash}/>'

    band_x = list(range(len(hist), len(hist) + HORIZON))
    band = " ".join(f"{X(x):.1f},{Y(float(y)):.1f}" for x, y in zip(band_x, q[0.9]))
    band += " " + " ".join(f"{X(x):.1f},{Y(float(y)):.1f}" for x, y in zip(band_x[::-1], q[0.1][::-1]))
    split_x = X(len(hist) - 0.5)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<polygon points="{band}" fill="#2563eb" opacity="0.15"/>',
        f'<line x1="{split_x:.1f}" y1="{pad}" x2="{split_x:.1f}" y2="{H-pad}" stroke="#ccc" stroke-dasharray="4 3"/>',
        poly(*series["history"]),
        poly(*series["actual"]),
        poly(*series["steered"]),
        poly(*series["no note"], dash='stroke-dasharray="5 3"'),
        f'<text x="{pad}" y="20">history (grey) · actual (black) · steered (blue, q10-q90 band) · no note (red dashed)</text>',
        "</svg>",
    ]
    (OUT / "forecast.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    main()
