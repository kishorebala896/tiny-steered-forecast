"""Tiny text-steered forecasting, from scratch.

The idea I wanted to poke at: a forecaster that reads numbers, plus a
separate translator that turns a plain-English note ("store closed for
renovation next week") into structured event markers the forecaster
already knows how to read. The note never touches the numbers directly.

Everything here is numpy and ridge regression on purpose. The interesting
part is the interface, not the model size.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

HIST = 56        # days of history the model gets to see
HORIZON = 14     # days it has to forecast
PATCH = 7        # one patch = one week, keeps the seasonal shape intact

# true event effects, in log space. the model has to learn these from data;
# they're only written down here so the data generator and the tests agree.
EVENT_LOG_EFFECT = {
    "holiday_dip": np.log(0.70),    # -30% while it lasts
    "promo_spike": np.log(1.40),    # +40% while it lasts
    "level_shift": np.log(1.25),    # +25% from the start day onward
}
EVENT_TYPES = list(EVENT_LOG_EFFECT)


@dataclass
class Event:
    kind: str
    start: int          # offset into the horizon, 0-based
    duration: int       # days; for level_shift this is "until the end"
    confidence: float = 1.0

    def active(self, h: int) -> bool:
        if self.kind == "level_shift":
            return h >= self.start
        return self.start <= h < self.start + self.duration


@dataclass
class Series:
    history: np.ndarray
    future: np.ndarray
    events: list[Event] = field(default_factory=list)   # events in the horizon
    dow0: int = 0                                       # day-of-week of future[0]


# ---------------------------------------------------------------------------
# synthetic data. boring on purpose: trend + weekly seasonality + noise,
# with events dropped into the horizon. if a model can't beat seasonal
# naive here, the steering story doesn't matter.
# ---------------------------------------------------------------------------

def make_series(rng: np.random.Generator, force_event: str | None = None) -> Series:
    level = rng.uniform(60, 160)
    trend = rng.uniform(-0.15, 0.35)                     # per day, in units
    weekly = rng.normal(0, 0.12, size=7)
    weekly -= weekly.mean()
    sigma = 0.09                                        # lognormal noise

    total = HIST + HORIZON
    t = np.arange(total)
    dow = (t + int(rng.integers(0, 7))) % 7
    log_y = np.log(level) + trend * t / level + weekly[dow]
    log_y = log_y + rng.normal(0, sigma, size=total) - sigma**2 / 2

    # a couple of past events in the history, so the history isn't sterile.
    # the forecaster sees their footprints but gets no markers for them.
    for _ in range(int(rng.integers(0, 3))):
        kind = EVENT_TYPES[int(rng.integers(0, len(EVENT_TYPES)))]
        start = int(rng.integers(7, HIST - 7))
        dur = int(rng.integers(2, 5)) if kind != "level_shift" else HIST - start
        for i in range(start, min(start + dur, HIST)):
            log_y[i] += EVENT_LOG_EFFECT[kind]

    # horizon events: this is the part history alone cannot know about
    events: list[Event] = []
    kinds = [force_event] if force_event else (
        [EVENT_TYPES[int(rng.integers(0, len(EVENT_TYPES)))]] if rng.random() < 0.65 else []
    )
    for kind in kinds:
        if kind is None:
            continue
        start = int(rng.integers(1, 9))
        dur = int(rng.integers(2, 5)) if kind != "level_shift" else HORIZON - start
        events.append(Event(kind, start, dur))
        for h in range(HORIZON):
            if events[-1].active(h):
                log_y[HIST + h] += EVENT_LOG_EFFECT[kind]

    y = np.exp(log_y)
    return Series(history=y[:HIST], future=y[HIST:], events=events, dow0=int(dow[HIST]))


def make_dataset(n: int, seed: int) -> list[Series]:
    rng = np.random.default_rng(seed)
    return [make_series(rng) for _ in range(n)]


# ---------------------------------------------------------------------------
# the translator. in Chronos-3 this is an LLM turning a free-form note into
# template statements; here it's a keyword parser, which is the honest
# placeholder version. same contract either way: text in, markers out.
# ---------------------------------------------------------------------------

_NOTE_PATTERNS = [
    ("holiday_dip", re.compile(r"holiday|closed|closure|renovation|easter|christmas|shutdown", re.I)),
    ("promo_spike", re.compile(r"promo|sale|discount|campaign|launch week", re.I)),
    ("level_shift", re.compile(r"new store|opening|opens|migration|failover|new location", re.I)),
]
_OFFSET_RE = re.compile(r"in (\d+) days?")
_DURATION_RE = re.compile(r"for (\d+) days?")
_WEEKDAY_RE = re.compile(r"next (monday|tuesday|wednesday|thursday|friday|saturday|sunday)", re.I)
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def translate_note(note: str, dow0: int, confidence: float = 1.0) -> list[Event]:
    """Turn one plain-English note into event markers.

    Returns [] when nothing matches — a note the translator can't parse
    should change nothing, not guess.
    """
    events = []
    for kind, pat in _NOTE_PATTERNS:
        if not pat.search(note):
            continue
        m = _OFFSET_RE.search(note)
        if m:
            start = int(m.group(1))
        else:
            w = _WEEKDAY_RE.search(note)
            if w:
                target = _WEEKDAYS.index(w.group(1).lower())
                start = (target - dow0) % 7
                if start == 0:
                    start = 7
            else:
                start = 2  # "next week"-ish notes land here; rough but explicit
        d = _DURATION_RE.search(note)
        duration = int(d.group(1)) if d else (HORIZON - start if kind == "level_shift" else 3)
        events.append(Event(kind, min(start, HORIZON - 1), duration, confidence))
    return events


def note_for_event(ev: Event) -> str:
    """Render an event back as the kind of note a planner would write."""
    templates = {
        "holiday_dip": f"Store closed for renovation in {ev.start} days for {ev.duration} days.",
        "promo_spike": f"Promo campaign starts in {ev.start} days for {ev.duration} days.",
        "level_shift": f"New store opening in {ev.start} days.",
    }
    return templates[ev.kind]


# ---------------------------------------------------------------------------
# features + ridge. patches of 7, seasonal lags, day-of-week, and (for the
# steered model) one marker column per event type. direct multi-horizon:
# one model, horizon step as a feature, no autoregressive rollout.
# ---------------------------------------------------------------------------

def _patch_means(log_hist: np.ndarray) -> np.ndarray:
    return log_hist.reshape(-1, PATCH).mean(axis=1)


def step_features(s: Series, h: int, events: list[Event] | None) -> np.ndarray:
    log_hist = np.log(s.history)
    patches = _patch_means(log_hist)
    lag7 = log_hist[-7 + (h % 7)] if h < 7 else log_hist[-14 + (h % 7)]
    trend_est = log_hist[-14:].mean() - log_hist[-28:-14].mean()
    dow = (s.dow0 + h) % 7
    dow_oh = np.zeros(7)
    dow_oh[dow] = 1.0
    feats = [
        1.0,
        *patches,
        log_hist[-1],
        lag7,
        trend_est,
        h / HORIZON,
        *dow_oh,
    ]
    if events is not None:
        for kind in EVENT_TYPES:
            active = [ev for ev in events if ev.kind == kind and ev.active(h)]
            feats.append(max((ev.confidence for ev in active), default=0.0))
    return np.array(feats)


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    A[0, 0] -= lam  # don't penalize the intercept
    return np.linalg.solve(A, X.T @ y)


class Forecaster:
    """Direct quantile forecaster. Median from ridge on log y; the other
    quantiles are the median shifted by train-residual quantiles. Crude,
    but it makes calibration a thing you can measure instead of assume."""

    def __init__(self, steered: bool):
        self.steered = steered
        self.w: np.ndarray | None = None
        self.resid_q: dict[float, float] = {}

    def _design(self, data: list[Series], use_events: bool):
        X, y = [], []
        for s in data:
            ev = s.events if use_events else None
            for h in range(HORIZON):
                X.append(step_features(s, h, ev))
                y.append(np.log(s.future[h]))
        return np.array(X), np.array(y)

    def fit(self, data: list[Series]) -> "Forecaster":
        X, y = self._design(data, self.steered)
        self.w = ridge_fit(X, y)
        resid = y - X @ self.w
        self.resid_std = float(np.std(resid))
        for q in (0.1, 0.25, 0.5, 0.75, 0.9):
            self.resid_q[q] = float(np.quantile(resid, q))
        return self

    def predict(self, s: Series, events: list[Event] | None = None,
                quantiles=(0.1, 0.5, 0.9)) -> dict[float, np.ndarray]:
        ev = (events if events is not None else s.events) if self.steered else None
        X = np.array([step_features(s, h, ev) for h in range(HORIZON)])
        log_med = X @ self.w + self.resid_q[0.5]
        return {q: np.exp(log_med + (self.resid_q[q] - self.resid_q[0.5])) for q in quantiles}


class AggregateForecaster:
    """Forecast the horizon total (or peak) directly, instead of adding up
    per-step forecasts and hoping the errors cancel. They don't, quite:
    errors across steps are correlated, and a sum of medians is not the
    median of a sum when the noise is skewed."""

    def __init__(self, kind: str = "sum", steered: bool = True):
        assert kind in ("sum", "max")
        self.kind = kind
        self.steered = steered
        self.w: np.ndarray | None = None

    def _feats(self, s: Series, events: list[Event] | None) -> np.ndarray:
        # reuse the h=0 features minus the per-step bits, plus event coverage
        base = step_features(s, 0, None)
        if not self.steered:
            return base
        ev = events if events is not None else s.events
        coverage = []
        for kind in EVENT_TYPES:
            days = sum(1 for h in range(HORIZON)
                       if any(e.kind == kind and e.active(h) for e in ev))
            coverage.append(days / HORIZON)
        return np.concatenate([base, coverage])

    def fit(self, data: list[Series]) -> "AggregateForecaster":
        X = np.array([self._feats(s, None) for s in data])
        if self.kind == "sum":
            y = np.array([np.log(s.future.sum()) for s in data])
        else:
            y = np.array([np.log(s.future.max()) for s in data])
        self.w = ridge_fit(X, y)
        return self

    def predict(self, s: Series, events: list[Event] | None = None) -> float:
        return float(np.exp(self._feats(s, events) @ self.w))


# ---------------------------------------------------------------------------
# baselines and the "LLM reviser" strawman
# ---------------------------------------------------------------------------

def seasonal_naive(s: Series) -> np.ndarray:
    last_week = s.history[-7:]
    return np.tile(last_week, 2)[:HORIZON]


def reviser_forecast(base: np.ndarray, s: Series, rng: np.random.Generator) -> np.ndarray:
    """Simulate asking an LLM to revise the forecast numbers directly.

    It reads the same note, gets the direction right, but the magnitude is
    eyeballed (noisy), and occasionally it invents an event that isn't
    there. This is a simulation of a failure mode, not a measurement of
    any real LLM — the demo says so out loud.
    """
    out = base.copy()
    for ev in s.events:
        eyeballed = EVENT_LOG_EFFECT[ev.kind] * rng.uniform(0.5, 1.3)
        for h in range(HORIZON):
            if ev.active(h):
                out[h] *= np.exp(eyeballed)
    if rng.random() < 0.10:  # phantom event
        start = int(rng.integers(0, 10))
        for h in range(start, min(start + 3, HORIZON)):
            out[h] *= np.exp(rng.uniform(-0.3, 0.3))
    return out


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def mae(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - actual)))


def pinball(pred_q: np.ndarray, actual: np.ndarray, q: float) -> float:
    diff = actual - pred_q
    return float(np.mean(np.where(diff >= 0, q * diff, (q - 1) * diff)))


def interval_coverage(lo: np.ndarray, hi: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean((actual >= lo) & (actual <= hi)))
