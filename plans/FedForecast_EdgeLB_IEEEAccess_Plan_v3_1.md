# Research plan v3.1: federated workload forecasting for edge load balancing (target: IEEE Access)

Supersedes plan v3. Locked on 5 Dec 2026, after the ECW-08 discovery runs (Cells 9–11) and before ECW-09 or Alibaba is opened.

## 1. Change log from v3 (all changes made on discovery data only)

1. C2 re-specified. v3 predicted that pinball (q = 0.9) training would help. On ECW-08 it made latency worse: in regime Q, by 6.1 s against reactive (CI 5.2 to 7.0 s), and in regime P in 2 of 3 seeds. The offset clause was also mis-specified, because pinball adds an upward offset by design. C2 now predicts the observed direction in regime Q.
2. C3 gains a directional part. FedAvg + fine-tune (MSE) beat reactive under queue-aware dispatch in all 3 discovery seeds (paired CI −5.6 to −1.8 s).
3. C5 added. Online bias correction rc1 (forecast plus the previous hour's own error) beat reactive in regime P in all 3 discovery seeds (−404, −796, −1,006 s). It passed the rule set before Cell 11 ran. rc24 was tested under the same rule and dropped.
4. Kill rule moved to the two central claims, C1 and C3b.
5. The pass statistic changed from "gain > between-seed SD" (flawed for paired designs) to one-sided paired t-tests with Holm correction.

## 2. Frozen configuration (no changes after this point)

- Data split per server: train hours 0–503, validation 504–575, test 576–719. Input window 24 h, with hour-of-day sine and cosine. Each server is scaled by its own training mean.
- Server samples: 5 seeds; seed s draws 50 servers with numpy default_rng(s).choice(N, 50, replace=False), sorted.
- Model: one-layer GRU, hidden size 32, linear head.
- FedAvg: 5 local epochs per round, batch 128, Adam lr 3e-3 (fresh each round), at most 100 rounds, stop after 10 rounds without validation improvement. Per-round seeded generators.
- Fine-tune: from the best FedAvg state, same loss, batch 128, lr 3e-3, at most 30 epochs, patience 5 on the server's own validation loss.
- Centralized reference (C4 only): pooled data, batch 32, lr 1e-3, at most 30 epochs, patience 5.
- Losses: MSE; pinball q = 0.9.
- rc1: the forecast for hour t plus (actual minus forecast) at hour t−1; zero correction in the first test hour.
- Simulator: ρ = 0.9 primary (0.5–0.8 secondary); mean task work 60; background = 0.8 × load / own training maximum, capped at 0.95; share floor 0.05; capacities {1, 2, 4} drawn with default_rng(1000 + s); task stream from default_rng(2000 + s).
- Regime P: hourly placement proportional to estimated spare capacity, no queue feedback.
- Regime Q: per-task dispatch to the server with the smallest expected completion time, using live queued work and the estimated background.

## 3. Confirmatory hypotheses (each tested on ECW-09 and on Alibaba 2018 separately)

| ID | Regime | Prediction (p95 latency unless stated) |
|---|---|---|
| C1 | P | FedAvg + fine-tune (MSE) is worse than reactive (last-hour load) |
| C2 | Q | FedAvg + fine-tune (pinball 0.9) is worse than FedAvg + fine-tune (MSE) |
| C3a | Q | Oracle gain over reactive is below 5% of reactive p95 (mean over seeds) |
| C3b | Q | FedAvg + fine-tune (MSE) is better than reactive |
| C4 | forecast | FedAvg + fine-tune (MSE) median MAE is within 20% of centralized MAE (mean over seeds) |
| C5 | P | FedAvg + fine-tune (MSE) + rc1 is better than reactive |

## 4. Statistics and decision rules

- Five seeds per dataset. For C1, C2, C3b and C5: one-sided paired t-test on seed-level p95 differences in the predicted direction, Holm-adjusted across these four tests within each dataset, α = 0.05. 95% CIs are reported. C3a and C4 are threshold checks.
- Per-hour paired Wilcoxon tests within each seed are reported as supporting evidence only.
- Kill rule: if C1 and C3b both fail on both confirmation datasets, no paper comes out of this work.
- If C5 fails on both datasets, the paper drops its constructive element and reports a regime study only.
- Results on secondary load levels (ρ = 0.5–0.8) and secondary regimes (local-only, FedProx) are reported as exploratory.

## 5. Data roles

| Role | Data | Status at lock |
|---|---|---|
| Discovery | ECW-08 | Used in Cells 1–11 |
| Confirmation 1 | ECW-09 (1,022 servers) | Downloaded, not opened |
| Confirmation 2 | Alibaba cluster-trace-v2018 machine usage | Not downloaded |

## 6. Required disclosures in the manuscript

The pilot history (plan v3, section 2); the open-loop simulator as a deviation from the registered scheduler; the flawed pilot-(b) pass rule; the convergence fixes; the 100-round cap, which some MSE runs reach, with fine-tuned MAE unchanged against the 200-round setup (0.00941 against 0.00951); every hypothesis change in section 1, all made on discovery data before the confirmation data was opened.

## 7. Sequence

Cell 12: train the frozen forecasters on ECW-09 for 5 seeds. Cell 13: run regimes P and Q and the C1–C5 tests on ECW-09. Cells 14–15: Alibaba 2018. Then the secondary grid, then the manuscript.
