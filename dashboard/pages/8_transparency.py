"""Research transparency."""

import json

import pandas as pd
import streamlit as st
from common import ROOT, frozen

f = frozen()
m = f.manifest
st.title("Research transparency")
c = st.columns(4)
c[0].metric("Estimator runs", f"{m['runs']:,}")
c[1].metric("Failed runs (kept)", f"{m['failed_runs']:,}")
c[2].metric("of which diverged", f"{m['diverged_runs']:,}")
c[3].metric("Excluded runs", m["excluded_runs"])
bad = f.verify()
if bad:
    st.error("Checksum mismatch: " + ", ".join(bad))
else:
    st.success(f"All {len(m['files'])} frozen files match their checksums.")

st.subheader("Provenance")
st.json(
    {
        k: m[k]
        for k in (
            "created",
            "run_commit",
            "analysis_commit",
            "settings_hash",
            "plan_hash",
            "configuration_sha256",
            "history",
        )
    }
)
st.subheader("Dataset")
st.markdown(
    "MVSEC (Zhu et al. 2018, RA-L 3(3), 2032 to 2039), licence CC BY-SA 4.0. Derived series shown here are shared under the same licence. "
    "Raw recordings are not redistributed."
)
s = pd.DataFrame(json.loads((ROOT / "data/manifests/sequences.json").read_text())["sequences"]).T
st.dataframe(
    s[["role", "platform", "duration_s", "events", "speed_rms", "reference_lag", "lag_residual"]].astype(str),
    width="stretch",
)
st.subheader("Configuration")
a, b = st.tabs(["Estimators", "Evaluation plan"])
a.json(json.loads((ROOT / "configs/models_frozen.json").read_text()))
b.code((ROOT / "configs/benchmark.yaml").read_text(), language="yaml")
st.subheader("Statistical method")
st.markdown("""
* The recording is the unit of analysis. Three replicates per recording are averaged and never counted as independent samples.
* Real data: paired block bootstrap (5 s blocks) per recording. With two primary recordings no population-level significance is claimed.
* Synthetic data: exact sign-flip test over 12 recordings with Holm correction.
* Hypotheses, metrics and decision rules were fixed before any test recording was processed. A timing error required a complete repetition (freeze 2) with the same rules; see `results/superseded/README.md`.
""")
st.subheader("Known limitations")
st.markdown((ROOT / "docs/limitations.md").read_text().split("\n", 1)[1])
st.subheader("Reproduce")
st.code(
    "pip install -e '.[dev]'\npytest\npython scripts/fetch_mvsec.py indoor_flying2 --root data/raw\npython experiments/run_benchmark.py "
    "--stratum hexacopter",
    language="bash",
)
st.markdown("Full instructions: `docs/reproducibility.md`.")
