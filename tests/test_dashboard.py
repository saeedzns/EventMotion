"""Every dashboard page must render from the repository alone."""

import pytest

from eventmotion.reporting.results import FROZEN, SEQUENCE_NAMES, Frozen, headline
from eventmotion.utilities.config import ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = sorted((ROOT / "dashboard" / "pages").glob("*.py"))
pytestmark = pytest.mark.skipif(not (FROZEN / "manifest.json").exists(), reason="results not frozen yet")


@pytest.fixture(autouse=True)
def _path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))


def page(name):
    return AppTest.from_file(str(next(p for p in PAGES if name in p.name)), default_timeout=60)


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_page_renders(path):
    at = AppTest.from_file(str(path), default_timeout=60).run()
    assert not at.exception, at.exception
    assert not at.error and at.title


def test_navigation_opens_overview():
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "EventMotion"


def test_overview_shows_frozen_headline():
    at = page("overview").run()
    n = headline(Frozen())
    shown = {m.label: m.value for m in at.metric}
    for s in ("indoor_flying2", "indoor_flying3"):
        assert shown[f"M4 relative to M3, {SEQUENCE_NAMES[s]}"] == n[f"h1_change_{s}"]
    assert n["h1_verdict"] in " ".join(m.value for m in at.markdown)


def test_every_sweep_and_selection_renders():
    at = page("robustness").run()
    for o in at.selectbox[0].options:
        at.selectbox[0].select(o).run()
        assert not at.exception, o
    at = page("trajectories").run()
    at.multiselect[0].set_value([]).run()
    assert at.warning and not at.exception  # empty selection is explained, not a crash
    at = page("fusion").run()
    at.selectbox[1].select("burst").run()
    assert not at.exception


def test_missing_results_are_reported(monkeypatch, tmp_path):
    import common

    monkeypatch.setattr(common, "FROZEN", tmp_path)
    at = page("efficiency").run()
    assert at.error and "No frozen results" in at.error[0].value
