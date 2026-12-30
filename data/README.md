# Data

Raw recordings are **not** stored in this repository.

* `manifests/sequences.json`: roles, crop intervals, clock lags and SHA-256 of the converted files.
* `manifests/raw_sha256.txt`: SHA-256 of the downloaded MVSEC files (outdoor files are sparse excerpts, so their hash depends on `--seconds 100`).

To rebuild (about 15 GB of free space at a time):

```bash
export EVENTMOTION_DATA=$PWD/data
python scripts/fetch_mvsec.py indoor_flying2 --root data/raw          # repeat per sequence; outdoor: add --seconds 100
python scripts/convert_mvsec.py indoor_flying2                        # writes data/processed/indoor_flying2
python scripts/prepare_sequences.py                                   # should reproduce manifests/sequences.json
```

Licence of MVSEC: CC BY-SA 4.0. Cite Zhu et al. (2018), doi 10.1109/LRA.2018.2800793. Details: [`docs/dataset_documentation.md`](../docs/dataset_documentation.md).
