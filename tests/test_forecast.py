import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from forecast import (  # noqa: E402
    EVENT_LOG_EFFECT,
    HORIZON,
    AggregateForecaster,
    Event,
    Forecaster,
    interval_coverage,
    mae,
    make_dataset,
    note_for_event,
    seasonal_naive,
    translate_note,
)


def _fit():
    train = make_dataset(400, seed=7)
    return train, Forecaster(steered=True).fit(train), Forecaster(steered=False).fit(train)


def test_translator_roundtrip():
    for kind in EVENT_LOG_EFFECT:
        ev = Event(kind, start=3, duration=3)
        parsed = translate_note(note_for_event(ev), dow0=0)
        assert len(parsed) == 1
        assert parsed[0].kind == kind
        assert parsed[0].start == 3


def test_translator_weekday_and_gibberish():
    # dow0 = Monday (0); "next friday" is 4 days out
    parsed = translate_note("Store closed next friday for 2 days.", dow0=0)
    assert parsed and parsed[0].kind == "holiday_dip" and parsed[0].start == 4
    # a note with no recognizable event changes nothing
    assert translate_note("Q3 planning moved to the big room.", dow0=0) == []


def test_learned_effects_near_truth():
    _, steered, _ = _fit()
    for i, kind in enumerate(EVENT_LOG_EFFECT):
        learned = steered.w[-3 + i]
        assert abs(learned - EVENT_LOG_EFFECT[kind]) < 0.08, kind


def test_steering_beats_no_note_on_event_series():
    _, steered, plain = _fit()
    test = [s for s in make_dataset(200, seed=99) if s.events]
    s_mae = np.mean([mae(steered.predict(s)[0.5], s.future) for s in test])
    p_mae = np.mean([mae(plain.predict(s)[0.5], s.future) for s in test])
    n_mae = np.mean([mae(seasonal_naive(s), s.future) for s in test])
    assert s_mae < p_mae < n_mae


def test_wrong_note_hurts_and_shrinkage_helps():
    _, steered, _ = _fit()
    test = [s for s in make_dataset(200, seed=99) if not s.events]
    base = np.mean([mae(steered.predict(s)[0.5], s.future) for s in test])
    wrong = np.mean([mae(steered.predict(s, events=[Event("holiday_dip", 3, 3)])[0.5], s.future)
                     for s in test])
    shrunk = np.mean([mae(steered.predict(
        s, events=[Event("holiday_dip", 3, 3, confidence=0.5)])[0.5], s.future) for s in test])
    assert wrong > base
    assert base < shrunk < wrong


def test_interval_coverage_roughly_nominal():
    _, steered, _ = _fit()
    test = make_dataset(200, seed=99)
    lo = np.concatenate([steered.predict(s)[0.1] for s in test])
    hi = np.concatenate([steered.predict(s)[0.9] for s in test])
    act = np.concatenate([s.future for s in test])
    cov = interval_coverage(lo, hi, act)
    assert 0.72 < cov < 0.88


def test_quantiles_are_ordered():
    _, steered, _ = _fit()
    s = make_dataset(1, seed=1)[0]
    q = steered.predict(s, quantiles=(0.1, 0.25, 0.5, 0.75, 0.9))
    stack = np.stack([q[k] for k in sorted(q)])
    assert np.all(np.diff(stack, axis=0) >= 0)


def test_direct_peak_beats_max_of_medians():
    train, steered, _ = _fit()
    agg = AggregateForecaster("max", steered=True).fit(train)
    test = make_dataset(200, seed=99)
    true_max = np.array([s.future.max() for s in test])
    naive_max = np.array([steered.predict(s)[0.5].max() for s in test])
    direct_max = np.array([agg.predict(s) for s in test])
    assert mae(direct_max, true_max) < mae(naive_max, true_max)
    # and the naive version is biased low, the direct one roughly isn't
    assert np.mean(naive_max - true_max) < -5
    assert abs(np.mean(direct_max - true_max)) < abs(np.mean(naive_max - true_max))


def test_shapes():
    _, steered, _ = _fit()
    s = make_dataset(1, seed=2)[0]
    assert steered.predict(s)[0.5].shape == (HORIZON,)
    assert seasonal_naive(s).shape == (HORIZON,)
