# Research plan v3: federated workload forecasting for edge load balancing (target: IEEE Access)

Supersedes plan v2. Written on 5 Dec 2026, after the ECW-08 pilot and before any held-out data is opened.

## 1. Fixed decisions

Working title: Federated Workload Forecasting for Edge Load Balancing: Error Persistence, Quantile Training and Dispatch Regimes on Real Edge Traces

Paper type: empirical comparative study. This has been the paper type since day 0 and does not change.

Data roles:

| Role | Data | Status |
|---|---|---|
| Discovery | ECW-08 (797 edge servers, 720 h) | In use; all results so far come from here |
| Confirmation 1 | ECW-09 (1,022 edge servers, 720 h, a different month) | Downloaded, not opened |
| Confirmation 2 | Alibaba cluster-trace-v2018 machine usage | Not downloaded |

Discovery results are reported as exploratory. Only confirmation results support confirmatory claims.

## 2. Pilot history (all of it goes into the paper)

1. Pilot (a), forecasting. FedAvg capped at 30 rounds failed. After an under-training fix (early stopping, maximum 200 rounds), FedAvg + fine-tune passed. Median MAE was 0.00951 against 0.01170 for seasonal-naive-24h. Centralized training reached 0.00840.
2. Pilot (b), placement with hourly open-loop split (a deviation from the registered scheduler). It failed. Reactive (last-hour load) p95 was 2,902 s, FedAvg + fine-tune 4,978 s and the oracle 1,639 s, although reactive had the worst MAE.
3. Diagnosis. The share-error mechanism was refuted (Cell 6). Persistence was partly supported (Cell 7): FedAvg + fine-tune carried a fixed per-server offset (11.1% of its MSE, against 0% for reactive), overload runs lasted up to 10.3 h (reactive 4.7 h), and the deepest backlog was about 1.8 times reactive's.
4. Pilot (b) v2, the registered queue-aware dispatcher. It failed the pre-set rule. The ordering was oracle 137.6 s, FedAvg + fine-tune 140.3 s, reactive 142.9 s and queue-only 156.2 s. The rule compared the gain with the between-seed SD of absolute p95 (5.3 s), which is the wrong noise yardstick for a paired design. The verdict was left as FAIL. Confirmatory tests below use paired statistics instead.

## 3. Confirmatory hypotheses (fixed before ECW-09 or Alibaba is opened)

Regime P is hourly open-loop placement (Cell 5 simulator). Regime Q is per-task queue-aware dispatch (Cell 8 simulator). Both use ρ = 0.9 as the primary load; the other four load levels are secondary.

- C1 (regime P). Reactive last-hour placement gives lower p95 latency than MSE-trained FedAvg + fine-tune, even though its MAE is higher.
- C2 (regime P). Pinball-trained (q = 0.9) FedAvg + fine-tune gives lower p95 latency than MSE-trained FedAvg + fine-tune, and a smaller fixed per-server offset (share of MSE).
- C3 (regime Q). The oracle's p95 gain over reactive is below 5% of reactive p95, and FedAvg + fine-tune p95 is no worse than reactive.
- C4 (federation). FedAvg + fine-tune median MAE is within 20% of centralized training.

## 4. Analysis and decision rules

- Five seeds per dataset. Each seed is an independent 50-server sample.
- Primary test: paired seed-level difference in p95, with a 95% t confidence interval. A hypothesis passes on a dataset when the interval excludes zero in the predicted direction (for C3, when the bounds hold).
- Supporting test: per-hour paired Wilcoxon within each seed, with Holm correction across C1–C3.
- Kill rule: if C1 and C2 both fail on both confirmation datasets, no paper comes out of this line of work.
- The forecaster configuration (rounds, local epochs, batch size, learning rate) is fixed on ECW-08 in Cell 9 and then frozen.

## 5. Positioning: claimed and not claimed

Not claimed as new, cited instead: forecast accuracy failing to translate into decision quality (HRS, arXiv 2508.12839; arXiv 2606.13513); pinball or asymmetric losses for provisioning (arXiv 2609.17297; HRS); carried-over backlog under workload uncertainty (arXiv 2611.04425); federated workload forecasting (P3Forecast, IPDPS 2025; FedMV, Cluster Computing 2026); FPLB (Scientific Reports 2026).

Claimed: on real per-server edge traces, a federated, personalized forecaster can carry a fixed per-server offset that drives tail latency under hourly placement, while its MAE looks better; quantile (pinball) training in the federated setting changes this; and the value of forecasting differs sharply between hourly placement and queue-aware dispatch.

Papers marked as not read in full must be read before the related-work section is written.

## 6. Disclosures required in the manuscript

The open-loop simulator was a deviation from the registered scheduler. The pilot-(b) pass rule was flawed. The FedAvg convergence fix was made after the first failure. Discovery and confirmation data roles are stated as above.

## 7. Sequence

1. Cell 9: on ECW-08, retrain FedAvg with a faster-converging setup (5 local epochs, batch 128, learning rate 3e-3) using both MSE and pinball losses, fine-tune, and save forecasts.
2. Cell 10: run both simulators on the Cell 9 forecasts (ECW-08, discovery). Freeze the configuration.
3. Cells 11–12: open ECW-09 and run C1–C4 with five seeds.
4. Cells 13–14: download Alibaba 2018, map machines to servers, and run C1–C4.
5. Secondary grid: the other four load levels, local-only, centralized and FedProx regimes.
6. Write the manuscript only after the confirmation results are in.
