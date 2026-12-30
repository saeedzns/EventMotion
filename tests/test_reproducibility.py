"""Determinism, integrity of frozen results, and agreement of published numbers with them."""

import json
import re

import numpy as np
import pytest

from eventmotion.datasets.synthetic import make_sequence
from eventmotion.evaluation.benchmark import run_estimator
from eventmotion.fusion.eskf import FusionConfig
from eventmotion.optical_flow.frontend import FrontendConfig, run_frontend
from eventmotion.reporting.results import FROZEN, Frozen, headline
from eventmotion.utilities.config import ROOT, config_hash, file_sha256, load_config

needs_results = pytest.mark.skipif(not (FROZEN / "manifest.json").exists(), reason="results not frozen yet")


@pytest.fixture(scope="module")
def frozen():
    return Frozen()


def test_same_seed_same_result():
    def once():
        s = make_sequence("rich", 3.0, seed=9, small=True)
        v = run_frontend(s.events, s.camera, FrontendConfig(method="lk_count", window=0.05), 0.02, 2.9)
        return run_estimator(s, v, "M4", FusionConfig())[2]

    a, b = once(), once()
    np.testing.assert_array_equal(a.v, b.v)
    np.testing.assert_array_equal(a.gamma, b.gamma)


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1}) != config_hash({"a": 1, "b": 3})


@needs_results
def test_frozen_files_match_their_checksums(frozen):
    assert frozen.verify() == []


@needs_results
def test_configurations_are_those_of_the_freeze(frozen):
    m = frozen.manifest
    for f, h in m["configuration_sha256"].items():
        assert file_sha256(ROOT / f) == h, f
    assert config_hash(load_config(ROOT / "configs" / "benchmark.yaml")) == m["plan_hash"]
    assert config_hash(json.loads((ROOT / "configs" / "models_frozen.json").read_text())) == m["settings_hash"]


@needs_results
def test_frozen_runs_are_complete(frozen):
    r, plan = frozen.runs, load_config(ROOT / "configs" / "benchmark.yaml")
    assert len(r) == frozen.manifest["runs"] and frozen.manifest["excluded_runs"] == 0
    assert not r.duplicated(["stratum", "sequence", "condition", "replicate", "model"]).any()
    for st, s in plan["strata"].items():
        n = len(s["sequences"] if s["real"] else s["seeds"])
        for c in (c for c, v in plan["conditions"].items() if st in v["strata"]):
            d = r[(r.stratum == st) & (r.condition == c) & (r.model == "M4")]
            assert len(d) == n * plan["replicates"], (st, c)
    assert (r.synthetic == (r.stratum == "synthetic")).all()


@needs_results
def test_statistics_can_be_recomputed(frozen):
    from eventmotion.evaluation import statistics as st

    blocks = json.loads((FROZEN / "blocks.json").read_text())
    for rec in frozen.stats["H1"]["sequences"]:
        if rec["ci95"] is None:
            continue
        x = {
            m: [
                b["mse"]
                for b in blocks
                if (b["sequence"], b["condition"], b["model"]) == (rec["sequence"], "nominal", m)
            ]
            for m in ("M4", "M3")
        }
        r, lo, hi = st.paired_block_ratio(x["M4"], x["M3"])
        np.testing.assert_allclose([r, lo, hi], [rec["log_ratio_blocks"], *rec["ci95"]], atol=2e-3)


@needs_results
@pytest.mark.parametrize("doc", ["README.md", "reports/findings.md", "reports/EventMotion_Research_Report.md"])
def test_published_numbers_match_frozen_results(frozen, doc):
    """Documents mark generated numbers as ``<!--key-->value<!--/-->``; each must equal the frozen value."""
    text = (ROOT / doc).read_text()
    found = re.findall(r"<!--([A-Za-z0-9_.]+)-->(.*?)<!--/-->", text)
    ref = headline(frozen)
    assert found, f"{doc} contains no traceable numbers"
    for k, v in found:
        assert v == ref[k], (doc, k)


def test_local_links_in_documents_resolve():
    missing = []
    for p in [
        *ROOT.glob("*.md"),
        *(ROOT / "docs").glob("*.md"),
        *(ROOT / "reports").glob("*.md"),
        *(ROOT / "data").glob("*.md"),
    ]:
        for link in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", p.read_text()):
            if not re.match(r"[a-z]+:", link) and not (p.parent / link).exists():
                missing.append(f"{p.relative_to(ROOT)} -> {link}")
    assert not missing, missing


def test_citation_keys_exist():
    keys = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "docs" / "references.bib").read_text(), re.M))
    used = set()
    for p in [*(ROOT / "docs").glob("*.md"), *(ROOT / "reports").glob("*.md")]:
        for group in re.findall(
            r"\[((?:[a-z]+\d{4}[a-z0-9]*|[a-z]+\d{4})(?:[,;] ?[a-z]+\d{4}[a-z0-9]*)*)\]", p.read_text()
        ):
            used |= set(re.split(r"[,;] ?", group))
    assert used and used <= keys, used - keys
