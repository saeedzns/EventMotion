# Contributing

1. Install: `pip install -e ".[dev,dashboard]"`.
2. Work on `research/eventmotion-development` or a branch from it. `main` holds the released state. Do not force-push shared branches.
3. Before opening a pull request run `ruff check .` and `pytest`.
4. Every change to an estimator needs a test with a known answer (finite differences, closed form, or synthetic ground truth).
5. **Frozen results.** Never edit files in `results/frozen/`. Changing `configs/benchmark.yaml`, `configs/models_frozen.json` or estimator code that affects results requires an amendment in
   `docs/research_protocol.md` and a new freeze with `experiments/analyse.py --replace --reason "..."`.
6. Tune on development recordings only. State in the pull request whether a result is exploratory or confirmatory.
7. Do not commit raw recordings, credentials or caches.
