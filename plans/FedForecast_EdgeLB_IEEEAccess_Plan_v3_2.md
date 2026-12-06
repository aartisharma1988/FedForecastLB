# Research plan v3.2: amendment to plan v3.1 (confirmation dataset 2)

Locked on 6 Dec 2026, after Confirmation 1 (ECW-09) and before any second confirmation data is downloaded or opened. Everything in plan v3.1 stays in force except section 5 (data roles) and section 7 (sequence), which this amendment replaces.

## 1. Confirmation 1 result (ECW-09, recorded before the change)

All six pre-registered tests passed: C1, C2, C3a, C3b, C4 and C5 (see cell13_confirm_regimes_ecw09_v1.json). The kill rule can no longer trigger, because C1 and C3b passed on one confirmation dataset.

## 2. Change: Alibaba cluster-trace-v2018 is replaced by Bitbrains GWA-T-12 fastStorage

Reason: Alibaba v2018 covers about 8 days. The frozen configuration needs 30 days of hourly data (train 21 days, validation 3 days, test 6 days). Fitting Alibaba would require changing the frozen configuration, which v3.1 forbids. Bitbrains GWA-T-12 fastStorage (enterprise VMs, about one month at 5-minute resolution) fits the frozen configuration without changes. It was already named as the second trace in plan v2.

Source: the GIFT-Eval copy on Hugging Face (dataset Salesforce/GiftEval, folder bitbrains_fast_storage).

## 3. Preprocessing rules (fixed before the data is opened)

1. Target variable: CPU usage. If several variates exist, use the one the dataset documentation identifies as CPU usage. If it cannot be identified, stop and decide before any training.
2. Resolution: hourly mean of the 5-minute values. If the source already provides an hourly version, use the 5-minute version and aggregate it, so the aggregation rule is known.
3. Window: the first 720 consecutive hourly values of each VM, aligned on each series' own start.
4. Inclusion: keep a VM only if all 720 hourly values exist with no missing values, and its training-period (hours 0–503) maximum is above zero and the series is not constant over the training period.
5. Scaling: one global min-max scaling over all included VMs, as ECW was released. Downstream mapping already uses each server's own training maximum, so this choice does not change any simulator input.
6. Sampling: if 50 or more VMs pass, seeds 0–4 each draw 50 with default_rng(s).choice, as in v3.1. If fewer than 50 pass, stop and decide before any training.
7. Everything else (model, FedAvg, fine-tune, rc1, simulator, statistics) is the frozen v3.1 configuration.

## 4. Data roles (replaces v3.1 section 5)

| Role | Data | Status |
|---|---|---|
| Discovery | ECW-08 | Done |
| Confirmation 1 | ECW-09 | Done; 6 of 6 tests passed |
| Confirmation 2 | Bitbrains GWA-T-12 fastStorage | Not downloaded |

## 5. Sequence (replaces v3.1 section 7)

Cell 14: download Bitbrains and audit structure only (series count, length, variates, missing values). Cell 15: preprocess by section 3 and train the frozen forecasters. Cell 16: regimes P and Q with tests C1–C5. Then the secondary grid (ρ = 0.5–0.8; local-only and FedProx), then the manuscript.

## 6. Additional disclosure

The manuscript states that Alibaba v2018 was named in plan v3.1 and replaced before it was opened, for the reason in section 2.
