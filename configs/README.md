# Configuration

| File | Purpose |
|---|---|
| `sequences.yaml` | dataset roles and calibration files |
| `benchmark.yaml` | evaluation plan: strata, conditions, ablations |
| `models_frozen.json` | estimator settings selected on development data by `experiments/tune.py` |

Hashes of all three inputs are stored with the frozen results. Changing a file invalidates the comparison with `results/frozen/`; `tests/test_reproducibility.py` detects it.
