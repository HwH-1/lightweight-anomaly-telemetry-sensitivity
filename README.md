# Lightweight Anomaly Telemetry Sensitivity

Reproducibility package for a controlled sensitivity study of ten lightweight anomaly detectors on NASA SMAP/MSL telemetry. The study varies training contamination (0–10%) and the budget of labelled anomalous points used for threshold calibration (0–100%) over ten seeds: 6,800 model fits and 27,200 metric records in total. The paper sources (`main.tex`, `supplement.tex`) and all figures are included.

## Repository layout

```
.
├── code/                       # analysis pipeline (Python 3, CPU only)
│   ├── config.py               # global settings: seeds, entities, algorithms, paths
│   ├── data_utils.py           # parquet loading, preprocessing, label handling
│   ├── models.py               # unified score(Xtr, Xte) API for the ten detectors
│   ├── evaluate.py             # AP (AUC-PR), ROC-AUC, best-F1 at label budgets
│   ├── run_experiments.py      # main two-stage experiment: cached scores -> raw_results.csv
│   ├── contcontrol.py          # S10: continuous-features-only contamination control
│   ├── crossfit_aligned.py     # cross-fitted share-of-gain recomputation (aligned protocol)
│   ├── crossfit_recompute.py   # C1/C4 recomputation from cached scores, no refitting
│   └── gen_s12.py              # LaTeX table row generator for the recomputed results
├── results/                    # all result tables
│   ├── raw_results.csv         # 27,200 records (10 detectors × 17 entities × 4 ε × 4 b × 10 seeds)
│   ├── fit_seconds.csv         # per-fit wall-clock time
│   ├── contcontrol_ap.csv      # S10 sensitivity control
│   ├── labeled_anomalies.csv   # entity-level anomaly intervals used by the scripts
│   └── recomputed/             # independent cross-fit recomputation
│       ├── crossfit_aligned_raw.csv
│       ├── crossfit_share.json
│       └── entity_level_significance.json
└── paper/                      # manuscript sources
    ├── main.tex
    ├── supplement.tex
    └── figs/                   # image1.png … image6.png
```

`README.md` is the only file added for publication; the contents of `code/`, `results/` and `paper/` are the original package files.

## Data sources

The input data are **not redistributed** in this repository. Obtain them from the original sources:

- **NASA Telemanom** (SMAP/MSL benchmark): the official anomaly labels `labeled_anomalies.csv` come from the [Telemanom repository](https://github.com/kh4l3d/Telemanom) (Hundman et al., 2018). The `config.py` file also lists a mirror of the raw telemetry.
- **`appleparan/telemanom`**: the per-entity parquet conversions used by `data_utils.py` are taken from the public Hugging Face dataset mirror [appleparan/telemanom](https://huggingface.co/datasets/appleparan/telemanom).

Place `labeled_anomalies.csv` and the per-entity `train_<CHANNEL>.parquet` / `test_<CHANNEL>.parquet` files in the local data directory referenced by `code/config.py` (`DATA_DIR`). The experiment covers 17 multivariate telemetry entities (25 or 55 features, 110,097 test points).

## Reproduction

Requirements: Python 3 with `numpy`, `pandas`, `scipy`, `scikit-learn` and `pyarrow` (for parquet). All experiments run on CPU. From the `code/` directory:

```bash
cd code
python run_experiments.py        # main study: cache anomaly scores, rebuild results/raw_results.csv
python contcontrol.py            # S10: inject noise into continuous features only
python crossfit_aligned.py       # cross-fitted share-of-gain, aligned with evaluate.py protocol
python crossfit_recompute.py     # C1 share-of-gain + C4 entity-level significance from cached scores
```

Before running, point the path constants at the top of `config.py` (and the `DS` / `SCORE_DIR` constants in the two recomputation scripts) to your local data and output directories. `run_experiments.py` is resumable: cached score files that load correctly are skipped.

## Reported figures

- 27,200 metric records from 6,800 fits across ten detectors, 17 entities, four contamination levels, four label budgets and ten seeds.
- Cross-fit share of the attainable F1 gain recovered by the first 5% of labelled anomalies: mean **100.2%**, per-detector range **92.9–111.0%**.
- Entity-level Wilcoxon signed-rank comparisons against the LOF reference: all Holm-adjusted **p ≥ 0.31** (no significant detector differences).

## License

MIT License

Copyright (c) 2026 The authors of this reproducibility package

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
