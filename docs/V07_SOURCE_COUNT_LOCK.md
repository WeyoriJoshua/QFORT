# Prospective CICIoT2023 class-directory source lock — 2026-12-21

The local researcher reported 309 .pcap.csv files in 34 native-label directories, all with the identical 39-predictor header. The source-only physical-record audit (no training/test performance) returned 46,776,700 records. This matches the layout and count reported in [Bidirectional Feature Subset Transfer for Intrusion Detection in IoT Communication Networks, §3.2](https://www.sistemasi.ftik.unisi.ac.id.sistemasi.org/index.php/stmsi/article/download/7048/1464#page=5) and [an independent CICIoT2023 data-quality audit](https://github.com/AbdurrahmanTolay/resource-aware-iot-xai). These reports also document 1,040 nonfinite records. They are count corroboration, not verification of the user's archive hash.

The original Table 3 population in [Neto et al., 2023](https://doi.org/10.3390/s23135941) is not identical. The protocol now explicitly names these two exports rather than forcing their population totals to agree.

| Family | Original Table 3 | Class-directory export | Delta |
|---|---:|---:|---:|
| Benign | 1,098,195 | 1,098,191 | -4 |
| Brute force | 13,064 | 13,064 | 0 |
| DDoS | 33,984,560 | 33,984,450 | -110 |
| DoS | 8,090,738 | 7,845,120 | -245,618 |
| Mirai | 2,634,124 | 2,634,054 | -70 |
| Recon | 354,565 | 690,534 | +335,969 |
| Spoofing | 486,504 | 486,458 | -46 |
| Web | 24,829 | 24,829 | 0 |
| Total | 46,686,579 | 46,776,700 | +90,121 |

The aggregate delta is 0.193% relative to Table 3; larger family-specific differences must not be hidden. No explanation or claim of publisher error is inferred from these counts.

The exact 34 native counts are executable constants in qfort/v07/protocol.py. Only these values are accepted for the class-directory layout. The full parsed-record check is mandatory even after successful physical-count preflight, as is the expected nonfinite-row count of 1,040. Both feature views use a common complete-case mask across all 39 native features, prior to hash bucketing. Expected valid population is 46,775,660; truth is determined by actual ingestion and reconciliation, not inferred from this expectation. Any disagreement stops the experiment. No invalid rows are imputed or source files modified.

These changes are fixed before v0.7 model training/outcomes. Existing NF benchmark results, the 1,600-cell design, five seeds, 25-round schedule, four architecture kinds, comparator rules and performance gate remain unchanged. The release is not a byte-identical copy of the originally published Table 3 population, nor an additional independent corpus beyond CICIoT2023.
