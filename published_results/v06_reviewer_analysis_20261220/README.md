# Q-FORT reviewer-requested archive analysis

Status: descriptive reanalysis of the original 1,900 archived cells. This is not fresh training, independent replication, or operational eligibility. Frozen inputs and the original 1%/80%/50% gate are unchanged.

Extract the metrics.csv tables from the three original verified ZIPs (see docs/INDEPENDENT_REPRODUCTION_PROTOCOL.md and published_results/v06_audit_20261220/integrity.json). From the repository root run:

```powershell
python tools/reviewer_archive_analysis.py --nf_cic_v2 PATH_TO_CIC_METRICS.csv --nf_ton_v2 PATH_TO_TON_METRICS.csv --nf_bot_v2 PATH_TO_BOT_METRICS.csv --out reviewer_reanalysis
```

The script checks the original metrics CSV hashes and exact Cartesian matrices, and writes four aggregate summaries. All rate values are proportions (multiply by 100 for percentages). Differences are Q-FORT minus named comparator. Higher/lower means are numerical directions, not favorable detection decisions; for FPR lower is preferred. Absolute differences within 1e-8 are classified near equal. IQR uses pandas linear quantiles. Cells and five seeds share one outer split per source; these are descriptive summaries, not 1,900 independent replications or significance tests. Timing is recorded per-cell CPU simulator duration, not actual device latency.

- seed_level_contrasts.csv: per-seed matched mean differences.
- paired_summary.csv: mean/median contrasts and directional counts, preserving all matched cells.
- method_distributions.csv: mean, median, quartiles and extrema of each endpoint.
- simulator_timing.csv: per-source architecture timing distributions.

Primary locked-BoT finding: fixed Q-FORT minus FedAvg is +12.02 percentage points in flow-weighted macro F1, +1.60 in group-balanced macro F1, and -9.12 in calibrated TPR at the 1% calibration target. These are post-hoc contrasts; methods do not operate at the same realized FPR. The original archived gate fails for all 900 BoT cells. No new claim of quantum advantage or operational robustness is warranted.
