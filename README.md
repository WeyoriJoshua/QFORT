# Q-FORT-Bench — development v0.1

Quantum federated optimisation, robustness and trustworthiness benchmark for network intrusion detection. **Development only: no publication-grade results yet.**

## Windows quick start
From an empty parent directory:
```powershell
git clone https://github.com/WeyoriJoshua/QFORT.git
cd QFORT
py -3.11 -m venv .venv_qfort
.\.venv_qfort\Scripts\python.exe -m pip install -r requirements.txt
.\.venv_qfort\Scripts\python.exe -m pytest -q
.\.venv_qfort\Scripts\python.exe -m qfort.run --synthetic --profile smoke --out results/smoke
```
For quantum runs install requirements-quantum.txt; use --models mlp,periodic,quantum. CPU is the current execution backend; CUDA support is planned, not yet implemented.

## Real data
Review the official download records in data/sources.json (also accessible through `python -m qfort.data sources`). UQ records are landing pages, not assumed direct binary URLs. Download the original archive, extract the CSV, and import it:
```powershell
.\.venv_qfort\Scripts\python.exe -m qfort.data import --dataset nf_unsw_v2 --file "D:\Downloads\NF-UNSW-NB15-v2.csv"
.\.venv_qfort\Scripts\python.exe -m qfort.run --dataset nf_unsw_v2 --profile development --out results/unsw_dev
```
For a direct HTTPS file URL supplied by the publisher, `qfort.data import --url URL --sha256 HASH --dataset ID` verifies the expected hash before accepting it (CSV only). Local imports record SHA-256 but are unverified against a publisher hash unless --sha256 is given. Do not interpret a locally calculated digest as source authentication. Raw data stay outside Git.

## Execution plan
1. Integrated foundation: data provenance, duplicate-aware split, deterministic partitions, classical and hybrid baseline, reference coverage, concentration and representation diagnostics.
2. Extended diagnostic/robustness: controlled paired observation worlds, matched counterfactual utility, stronger aggregators, selective aggregation, independent source replication and statistical design.
3. Frozen confirmatory benchmark: group/time holdouts, independent partitions/seeds, matched tuning and compute, calibrated utility and fairness, external validation, release and clean reproduction.

The development profile is not confirmatory. All split preprocessing currently uses a simulation-wide training-only scaler (not a privacy guarantee). The initial split groups identical model inputs, not hosts or time; no claim of deployment generalisation. No adaptive attacks, formal Byzantine guarantees, secure aggregation, hardware speedup or quantum advantage claims. See docs/protocol.md. Use unique output directories; existing results are never overwritten.

## Verified result staging
See [results policy](docs/results_policy.md) and [environment limitations](docs/environment.md). Use `python -m qfort.publish --run results/unsw_dev --name unsw_dev_v01` before reviewing and pushing a curated results bundle.

## v0.2 integrated development (Windows)
Preserve v0.1 results. Run `git pull --ff-only origin main`, then `.\RUN_V02.ps1 -Dataset nf_unsw_v2`. The existing verified dataset import is reused. See [v0.2 protocol](docs/V02_PROTOCOL.md). The runner validates, executes a synthetic smoke test, conducts a single integrated development campaign, seals a full local archive and stages a curated results bundle. It does not push results without review. Resume an interrupted campaign with `.\RUN_V02.ps1 -Dataset nf_unsw_v2 -ResumePath "results/v02_nf_unsw_v2_TIMESTAMP"` at completed experiment boundaries.


## v0.3 consolidated development (Windows)
After the v0.2 curated bundle is pushed, use `.\RUN_V03.ps1 -Datasets nf_unsw_v2`.
The run adds 552 new configurations and reuses 576 verified v0.2 controls.
See [v0.3 protocol](docs/V03_PROTOCOL.md) for the bounded tangent aggregator,
ablation matrix, optional additional datasets, limitations, resume and publication.

## v0.4 consolidated external replication (Windows)
Preserves v0.3 UNSW artifacts. Adds stable all-norm tangent clipping,
independent calibration at empirical 1% and 5% false-alarm targets, stronger
comparison controls and two external source campaigns. Run
`git pull --ff-only origin main`, then `.\RUN_V04.ps1` if the source CSVs are
already imported, or supply `-TonCsv` and `-CicCsv`. See
[the v0.4 protocol](docs/V04_PROTOCOL.md) for official source links,
qualification, matrix, calibration, limitations and resume. The 2,040 planned
runs are not results; qualification, complete execution and audit are required.

## v0.5 ambiguity-inclusive, reference-adaptive development
Preserves all earlier results. See [v0.5 protocol](docs/V05_PROTOCOL.md).
Run `git pull --ff-only origin main` and `.\RUN_V05.ps1` to reuse the
existing external imports, qualify, train 1,000 matched runs, reconstruct
recorded calibration/metrics, archive and stage aggregate-only results.
The new method uses a capped sample-count anchor, preserves conflicting-label
group multiplicities, and selects checkpoints by validation macro F1 and
low-FPR partial AUC. CPU simulations; development only, no quantum superiority
or deployment claims. Local score/membership arrays stay outside Git.

## v0.6 frozen independent-acquisition validation
See [v0.6 protocol](docs/V06_PROTOCOL.md) for the focused literature update,
source record, frozen 900-run matrix, matched controls, success criteria and
limits. Download and extract the official NF-BoT-IoT-v2 CSV, then run:
```powershell
.\RUN_V06.ps1 -BotCsv "E:\path\to\NF-BoT-IoT-v2.csv"
```
The launcher runs tests, synthetic preflight, data qualification, the full
campaign, archived-score audit, aggregate-only publication staging and local
ZIP/hash. The 900 planned runs are not results; no previous datasets are
trained again. Do not publish raw CSVs, score arrays, memberships or ZIPs.

## v0.7 prospectively locked stronger-comparator benchmark (Windows)

See [the v0.7 protocol](docs/V07_PROTOCOL.md). A separate CICIoT2023 source
acquisition, 1,500 federated cells and 100 pooled/local controls are planned,
not yet measured. FedProx, SCAFFOLD and local class-balanced SGD are compared
under matched vanilla-SGD conditions. Source-count checks, tested group-cache
accounting and a mandatory synthetic integration gate precede actual training.
Download the original CSV shards via the [official CIC portal](https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/), then:

```powershell
git pull --ff-only origin main
.\RUN_V07.ps1 -CsvDir "K:\CICIoT2023\CSV" -Workspace "K:\QFORT_v07"
```

Replace the CSV directory with your actual extracted shard location. No raw
features, memberships, scores or caches are copied to the repository. The
launcher seals a private full run and writes a separate reviewed-metric
aggregate ZIP for publication review. Do not publish results as validated
until the audit passes and the evidence is reviewed. This is a simulated
client/quantum experiment; the finite retained feature-group bucket is not the
full population and does not imply a deployment, privacy or quantum advantage.
