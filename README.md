# Supplementary material

**Manuscript:** Active QoS Probes Help Edge Intrusion Detectors Recognize Network Faults: A Labeled Fault–Attack Corpus and Held-Out-Run Evaluation (submitted for publication)

**Authors:** [author names]
**Contact:** [corresponding author, e-mail]
**Version:** 1.0, December 2026

## Contents

This package holds the data behind every table, figure and number in the manuscript, plus one script that recomputes them:

- the 454,018 flow-window records from 55 accepted experiment runs (five per scenario, 11 scenarios);
- the run manifest and the five-fold assignment that holds out whole runs;
- the out-of-fold predictions of all evaluated models and feature sets;
- the stored measurements that cannot be recomputed from predictions (inference timing, the single-split feature-cleaning experiment).

Fig. 1 of the manuscript is a schematic drawn in TikZ in the LaTeX source and has no data.

## Quick start

```
pip install numpy pandas pyarrow scipy matplotlib
python code/reproduce.py
```

The script runs in about a minute on a laptop. It downloads nothing and retrains no model. It writes the following to `output/`:

| Output | Manuscript item |
|---|---|
| `tables/models.tex` | Table II (nine classifiers) |
| `tables/arms.tex` | Table III (feature sets) |
| `tables/context.tex` | Table IV (capture contexts) |
| `tables/scenarios.tex` | Table V (scenario recall) |
| `tables/edge.tex` | Table VI (inference cost, from stored measurements) |
| `figures/models.pdf` | Fig. 2 |
| `figures/fault_scenarios.pdf` | Fig. 3 |
| `figures/paired_runs.pdf` | Fig. 4 |
| `figures/hard_runs.pdf` | Fig. 5 |
| `numbers.json` | Every other number quoted in the text, grouped by section |
| `check_against_manuscript.txt` | 50 quoted values compared with the manuscript |

Tested with Python 3.13, numpy 2.5, pandas 3.0, pyarrow 26, scipy 1.18 and matplotlib 3.11. All 50 checked values reproduce exactly, and the five generated tables match the manuscript row for row.

## Files

### data/

| File | Rows | Content |
|---|---|---|
| `flow_window_records.parquet` | 454,018 | One record per directional flow and window (61 columns, described below) |
| `run_manifest.csv` | 55 | Run identifier, scenario, class, repetition, start and end time, duration, record count |
| `fold_assignment.csv` | 275 | Fold (0–4), role (TRAIN or TEST) and class for every run in every fold; each fold trains on 44 runs and tests on 11 |
| `feature_sets.json` | – | Field lists of the Flow (20), QoS (5), Flow+QoS (25) and Full (30) feature sets, the fields excluded from all model inputs, and the seven fields dropped before modelling |

**Columns of `flow_window_records.parquet`:**

- **Identifiers and labels.** `Id` (record key used in all prediction files), `ExperimentRunId`, `RunKey`, `ExperimentName`, `ScenarioLabelId`, `ScenarioCode`, `MainLabel` (Normal, NetworkFault, CyberAttack), `SubLabel`, `RepeatNumber`, `DatasetSplit` (the earlier development split). Every record carries the condition scheduled for its run.
- **Capture context.** `DeviceId`, `DeviceName`, `DeviceType` (PC, Network, Gateway): the observation context the exporter assigned to the record's probe reading. Not a model input; used for Table IV and Section VI-B.
- **Flow identity.** `FlowKey`, `SourceIpHash`, `DestinationIpHash`, `SourcePort`, `DestinationPort`, `Protocol`. Not model inputs.
- **Window.** `WindowSeconds` (1, 5, 30 or 300), `WindowStartUtc`, `WindowEndUtc`, `HourOfDayUtc`, `DayOfWeekUtc`, `RecordedAt`.
- **Passive flow features (20).** Packet and byte counts; SYN, ACK, FIN and RST counts and ratios; UDP and ICMP ratios; `ActiveFlowCount`; distinct source ports, destination ports and destinations; `FlowDurationMilliseconds`; `AveragePacketSize` (bytes); `PacketsPerSecond`; `BytesPerSecond`.
- **Active QoS features (5).** `QosLatencyAvgMs` and `QosJitterAvgMs` (ms), `QosPacketLossAvgPercent` and `QosUptimeRatioPercent` (%), `QosReachabilityTransitionCount`. ICMP probes run every 5 s with a 2 s timeout. A record uses the readings of its window and may carry a reading forward for up to 15 s.
- **Derived fields in the Full set (5).** `QosOfflineDeviceCount`, `QosReachableDeviceCount`, `PacketRateDeviationFromWindowAvg`, `ByteRateDeviationFromWindowAvg`, `WindowSeconds`.
- **Dropped fields (7).** `QosAverageOfflineDurationSeconds` and six baseline-deviation fields. They were missing in 97.4% and 63.2–63.4% of the original training records, and no model uses them.

### predictions/

All files are out-of-fold: each record is predicted once, by models trained on the four other folds.

| File | Rows | Content |
|---|---|---|
| `oof_nine_models_full_schema.parquet` | 4,086,162 | Nine models × 454,018 records, Full feature set; `model_id`, `fold_id`, `y_pred` |
| `oof_qad_feature_sets.parquet` | 1,816,072 | QAD-EdgeIDS with the Flow, QoS, Flow+QoS and Full sets (`feature_set`) |
| `oof_catboost_feature_sets.parquet` | 908,036 | CatBoost with the Flow and Flow+QoS sets; its Full predictions are in the nine-model file |
| `qad_adaptive_path_variants.parquet` | 454,018 | Per record: QAD-EdgeIDS, QAD-EdgeIDS without its adaptive (ARF) path, the frozen ARF alone, the soft vote and CatBoost (Section V-C) |

Join any prediction file to the records on `Id`.

### results/

| File | Content |
|---|---|
| `run_level_wilcoxon.csv` | Run-level Wilcoxon tests with Holm families, as reported in Section V |
| `friedman.csv` | Friedman test over the nine models, with the permutation p-value of the original analysis |
| `edge_inference_measurements.csv` | Single-record CPU inference: Docker, two vCPUs, 4 GiB, five repetitions of 50 warm-up and 1,000 timed calls (Table VI) |
| `feature_cleaning_single_split.json` | 37-field against 30-field schema on the earlier development split (Section V-A) |
| `missingness_before_after.csv` | Per-field missingness behind the seven dropped fields |

## Definitions

- **Fold.** The five folds of `fold_assignment.csv` hold out complete runs, so records of a test run never appear in training.
- **Run-balanced macro-F1 (Eq. 4).** Within a fold, each record is weighted by one over its run's record count, macro-F1 is taken over the three classes, and the five fold values are averaged.
- **Fault-to-attack rate (FTAR, Eq. 5).** The share of fault records labelled attack, computed per fold and averaged. Other rates follow the same pattern.
- **Run-level tests.** Two-sided Wilcoxon signed-rank tests on paired run values, ties dropped, exact up to 20 nonzero pairs and a normal approximation beyond, with Holm correction inside each named family.

## Data notes

- **Accepted runs.** The platform logged 98 run attempts, integration tests included. 37 were cancelled and 6 completed runs were excluded from the dataset, which leaves the 55 accepted runs here. A run was accepted only if it completed, lasted at least 300 s, produced all four window lengths and traffic of the scheduled scenario, and kept the network configuration unchanged where the scenario required it. Cancelled and excluded attempts are not distributed.
- **`RepeatNumber`.** This is the repetition index assigned when a run was scheduled. Cancelled attempts kept their index, so the accepted runs of a scenario do not always carry 1–5 (brute force, for example, has 1, 2, 3, 6 and 7), and two idle runs (14 and 1038) both carry 3. No analysis uses this field; identify runs by `ExperimentRunId`.
- **Stored precision.** Flag ratios are stored with four decimals, `AveragePacketSize` with two, and `PacketsPerSecond` and `BytesPerSecond` with two (count divided by window length). In 300 s windows a flow with one packet therefore shows `PacketsPerSecond` = 0; this holds for 38,662 records. `PacketCount` and `WindowSeconds` are model inputs too, so the rate can be recovered.
- **Missing probe readings.** `QosLatencyAvgMs` and `QosJitterAvgMs` are empty in 498 records (0.11%) from five runs. The baselines impute them with a median fitted on the training data (Section IV-A). No other model input has missing values.

All other integrity checks pass:
- `Id` is unique and no record is duplicated.
- Labels are constant within each run and agree with `run_manifest.csv`.
- Every window lies inside its run and starts at a multiple of its length from the run start.
- `FlowKey` agrees with the hash, port and protocol columns.
- Every prediction file covers each record exactly once, in the fold where its run is held out.
- All 50 rows of `run_level_wilcoxon.csv` are reproduced from the prediction files.

## Privacy

The collection platform stores no packet payloads. IP addresses are pseudonymized with a keyed HMAC-SHA256 and truncated to 16 hexadecimal characters (`SourceIpHash`, `DestinationIpHash`, and the end points inside `FlowKey`). The key is not distributed. Because one key was used throughout, a host keeps the same pseudonym across runs. No column of the record file contains a dotted IPv4 address.

## Notes on reproduction

- **Friedman test.** The permutation p-value is a Monte Carlo estimate. The script draws its own 10,000 permutations, so its value can differ slightly from the stored 0.0365 of the original analysis. The test statistic, the asymptotic p-value (0.0516) and Kendall's W (0.385) reproduce exactly.
- **Figures.** The script draws the figures with matplotlib, so fonts can differ from the manuscript PDF. The plotted values are identical.
- **Values from material not in this package.** Two statements rest on material that is not distributed: inference timing (Table VI is taken from the stored measurements) and the drift flag of the frozen ADWIN detector (off in all five folds, read from the saved model checkpoints). The checkpoints are available from the authors on request.

## Not included

Trained model files, raw packet captures, the HMAC key and the platform source code [available from the authors on request / at <link>].

## License

[Data: e.g., CC BY 4.0. Code: e.g., MIT.]

## Citation

[Authors], "Active QoS Probes Help Edge Intrusion Detectors Recognize Network Faults: A Labeled Fault–Attack Corpus and Held-Out-Run Evaluation," submitted for publication, 2026.
