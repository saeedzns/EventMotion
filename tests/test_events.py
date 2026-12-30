import numpy as np
import pytest

from eventmotion.events.preprocessing import (
    Events,
    add_noise_events,
    background_activity_filter,
    event_rate,
    hot_pixel_mask,
    jitter_timestamps,
    normalise_timestamps,
    subsample,
    validate_events,
    window_edges,
)
from eventmotion.events.representations import count_image, time_surface, update_sae, voxel_grid


def make(n=2000, seed=0):
    r = np.random.default_rng(seed)
    return Events(np.sort(r.uniform(0, 1, n)), r.integers(0, 40, n).astype(np.int16),
                  r.integers(0, 30, n).astype(np.int16), r.integers(0, 2, n).astype(np.uint8))


def test_validation_sorts_drops_and_normalises_polarity():
    ev = Events(np.array([0.3, 0.1, 0.2, np.nan]),
                np.array([1, 2, 99, 1]), np.array([1, 1, 1, 1]), np.array([-1, 1, 1, 1]))
    out, info = validate_events(ev, 40, 30)
    assert list(out.t) == [0.1, 0.3] and list(out.p) == [1, 0]
    assert info == {"input": 4, "dropped": 2, "disordered": 1}
    with pytest.raises(ValueError):
        validate_events(Events(np.zeros(2), np.zeros(1), np.zeros(2), np.zeros(2)), 4, 4)


def test_normalise_timestamps():
    assert normalise_timestamps(make(), 0.5).t[0] < 0


@pytest.mark.parametrize("mode", ["duration", "count", "adaptive"])
def test_windows_are_contiguous_and_bounded(mode):
    ev = make()
    w = window_edges(ev.t, 0.0, 1.0, mode, duration=0.05, count=100, min_duration=0.03, max_duration=0.06)
    assert np.allclose(w[1:, 0], w[:-1, 1]) and (w[:, 1] > w[:, 0]).all()
    assert w[0, 0] == 0 and w[-1, 1] <= 1.0
    if mode == "count":
        n = np.diff(np.searchsorted(ev.t, w), axis=1).ravel()
        assert set(n[:-1]) == {100}
    if mode == "adaptive":
        d = np.diff(w, axis=1)
        assert d.min() >= 0.03 - 1e-9 and d.max() <= 0.06 + 1e-9


def test_window_errors():
    with pytest.raises(ValueError):
        window_edges(np.zeros(1), 1, 0)
    with pytest.raises(ValueError):
        window_edges(np.zeros(1), 0, 1, "nope")


def test_representations_conserve_events():
    ev = make()
    assert count_image(ev, 40, 30).sum() == len(ev)
    g = voxel_grid(ev, 40, 30, 5, 0.0, 1.0)
    assert g.sum() == pytest.approx((ev.p * 2.0 - 1).sum(), abs=1e-2)
    sae = np.full((2, 30, 40), -1e9)
    update_sae(sae, ev.t, ev.x, ev.y, ev.p)
    assert sae[ev.p[-1], ev.y[-1], ev.x[-1]] == ev.t[-1]
    s = time_surface(sae, 1.0)
    assert 0 <= s.min() and s.max() <= 1


def test_noise_filter_removes_isolated_events():
    ev = Events(np.array([0.0, 0.001, 0.5]), np.array([5, 6, 20], np.int16),
                np.array([5, 5, 20], np.int16), np.ones(3, np.uint8))
    assert list(background_activity_filter(ev, 40, 30).x) == [6]


def test_hot_pixel_detected():
    ev = make()
    n = 5000
    hot = Events(np.concatenate([ev.t, np.linspace(0, 1, n)]), np.concatenate([ev.x, np.full(n, 7, np.int16)]),
                 np.concatenate([ev.y, np.full(n, 9, np.int16)]), np.concatenate([ev.p, np.ones(n, np.uint8)]))
    m = hot_pixel_mask(hot, 40, 30)
    assert m[9, 7] and m.sum() == 1


def test_perturbations_are_seeded_and_ordered():
    ev = make()
    a, b = (subsample(ev, 0.3, np.random.default_rng(5)) for _ in range(2))
    assert np.array_equal(a.t, b.t) and 0.2 < len(a) / len(ev) < 0.4
    n = add_noise_events(ev, 1.0, 40, 30, np.random.default_rng(1))
    assert len(n) > len(ev) and (np.diff(n.t) >= 0).all()
    assert (np.diff(jitter_timestamps(ev, 0.01, np.random.default_rng(1)).t) >= 0).all()
    with pytest.raises(ValueError):
        subsample(ev, 0.0, np.random.default_rng(0))
    t, r = event_rate(ev, 0.1)
    assert r.mean() == pytest.approx(2000, rel=0.15) and len(t) == len(r)


def test_burst_perturbation_only_touches_degraded_intervals():
    from types import SimpleNamespace

    from eventmotion.evaluation import benchmark as bm

    rng = np.random.default_rng(0)
    n = 40_000
    t = np.sort(rng.uniform(0, 10, n))
    t[0] = 0.0
    ev = Events(t, rng.integers(0, 40, n), rng.integers(0, 30, n), rng.integers(0, 2, n))
    spec = {"burst": {"period": 4.0, "length": 1.0, "first": 2.0, "keep": 0.1, "noise_rate": 1.0}}
    seq = SimpleNamespace(events=ev, name="x", camera=SimpleNamespace(width=40, height=30))
    bm_replace, bm.replace = bm.replace, lambda s, events: SimpleNamespace(events=events)
    try:
        out = bm.perturb_events(seq, spec, 0).events
    finally:
        bm.replace = bm_replace

    def count(e, a, b):
        return int(((e.t >= a) & (e.t < b)).sum())

    assert np.all(np.diff(out.t) >= 0)
    assert count(out, 0, 2) == count(ev, 0, 2) and count(out, 3, 6) == count(ev, 3, 6)
    expected = 0.1 * count(ev, 2, 3) + 40 * 30
    assert abs(count(out, 2, 3) - expected) < 6 * np.sqrt(expected)
