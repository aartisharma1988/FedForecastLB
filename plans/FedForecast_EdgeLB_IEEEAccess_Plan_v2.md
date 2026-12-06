# Research plan v2: federated workload forecasting for proactive edge load balancing (target: IEEE Access)

Base paper: [Sharma 2026](https://doi.org/10.1038/s41598-026-66246-1), FPLB, Scientific Reports 16:27950.

## Framing

### Working title

Federated and Personalized Workload Forecasting for Proactive Edge Load Balancing: A Trace-Driven Study on Real Edge-Cloud and Cluster Workloads

### Paper type (fixed on day 0)

Empirical comparative study with a pre-specified grid and hypotheses written before any run. The paper is not a new-method claim, and it does not change type after results arrive.

### What the literature check changed from v1

1. The primary dataset is now the public ECW edge-cloud workload set released with DynEformer ([Huang 2023](https://doi.org/10.1145/3580305.3599453), not read in full). HRS describes ECW as 720 hours of upload-bandwidth load from more than 700 edge servers at 1-hour resolution ([Zhang 2025, HRS, arXiv 2508.12839](https://arxiv.org/abs/2508.12839)). These are edge servers from a commercial platform, which answers the objection that cluster machines are not fog nodes. Alibaba cluster-trace-v2018 (about 4,000 machines, 10-second sampling) stays as the second dataset.
2. A loss factor is added: MSE against an asymmetric (pinball, q = 0.9) loss. HRS, with centralized training, found that its scheduling-aware asymmetric loss alone cut the average profit loss of ten forecasting baselines by 27.9%. Nobody has tested whether that gain survives federated training on non-IID nodes.
3. Each client is one edge server with its own real trace. P3Forecast ([Kuang 2025](https://doi.org/10.1109/ipdps64566.2025.00038)) treats each whole provider or cluster as a client (seven clients). FedMV ([Randhi 2026](https://doi.org/10.1007/s10586-026-06053-5), not read in full) splits pooled data into 10 clients with a Dirichlet split. Neither feeds its forecasts into a scheduler.

### Closest work and the gap

| Work | Clients | Real data | Training regimes | Forecast drives scheduling? |
|---|---|---|---|---|
| [Sharma 2026](https://doi.org/10.1038/s41598-026-66246-1) FPLB | 50 simulated fog nodes | No (synthetic generator) | FedAvg + DP | Yes, load index |
| [Kuang 2025](https://doi.org/10.1109/ipdps64566.2025.00038) P3Forecast | 7 providers/clusters | Alibaba 2018, Google 2011, Philly, 3 HPC | Local GRU, FedAvg, FedProx, personalized (federated GAN) | No: RMSE and GAN MMD only |
| [Randhi 2026](https://doi.org/10.1007/s10586-026-06053-5) FedMV (not read in full) | 10 Dirichlet clients | Azure V2, Alibaba | Federated vs centralized | Not stated |
| [Zhang 2025](https://arxiv.org/abs/2508.12839) HRS | None (centralized) | ECT, ECW | Centralized, MSE vs asymmetric loss | Yes, greedy scheduler on 10 servers |
| [Vahabi 2025](https://doi.org/10.1109/ACCESS.2025.3569068) (not read in full) | None (centralized) | FaaS invocation counts | GP, RNN, transformer predictors | Yes, MILP scheduler; reported as robust to predictor accuracy |
| [Choppara 2025](https://doi.org/10.1109/ACCESS.2025.3563487) FLDQN (not read in full) | Fog nodes | Not stated in abstract | Federated DQN | Scheduler itself; no forecaster |

The gap that survives the check is that no paper crosses federated and personalized forecaster training, with one real edge server per client, against the latency outcome of the placement the forecast drives. The two papers read in full confirm half of this each. P3Forecast compares local, FedAvg, FedProx and personalized regimes but never schedules. HRS shows that the loss choice changes scheduling outcomes but trains centrally. Vahabi's abstract reports that a good scheduler can be robust to forecast accuracy. That supports H2 below and has to be addressed directly once the full text is read.

## Study design

### Research question and hypotheses

Question: on real non-IID edge workloads, which forecaster-training regime and which loss give fog/edge placement a latency advantage over reactive scheduling, and at what load does that advantage appear?

- H1. Personalized FL (FedAvg plus local fine-tuning) gives lower median per-node forecast error than FedAvg, and the gap widens with between-node heterogeneity (measured as the spread of per-node seasonal profiles).
- H2. Lower forecast error improves p95 latency only above a load threshold; below it, least-loaded matches every predictive variant within seed noise.
- H3. At matched MAE, the pinball (q = 0.9) loss lowers p95 latency and deadline misses more than MSE does, and this holds under federated training as well as centralized.
- H4. The best federated regime comes within a small, pre-stated margin of the centralized forecaster while exchanging far fewer bytes than raw-trace upload.

### Experiment grid

| Factor | Levels |
|---|---|
| Forecaster training | last-value, seasonal-naive, local-only GRU/LSTM, centralized (upper bound), FedAvg, FedProx, FedAvg + local fine-tune |
| Loss | MSE, pinball q = 0.9 |
| Scheduler | round-robin, least-loaded, power-of-two choices, DQN, predictive load index |
| Data | ECW (primary), Alibaba 2018 (secondary) |
| Nodes | 50 sampled servers (then 200 for scaling) |
| Load | 5 arrival-rate levels |
| Seeds | 5; paired Wilcoxon with Holm correction; 95% bootstrap CI |

Metrics: per-node MAE, under-prediction rate at peak hours, mean/p95/p99 latency, deadline-miss rate, cloud-offload fraction, bytes exchanged per round. DP is run at one ε as a side check only.

Simulation: each server's real series sets its background load; tasks arrive as a Poisson stream around each node's hourly rate, so ECW's 1-hour resolution is kept as given rather than interpolated. Compute stays on CPU or a T4 runtime, a few hours in total, with all results checkpointed to Drive.

### IEEE Access bar (10 recent fog/edge scheduling papers, read from abstracts)

| Paper | Workload | Simulator | Statistics | Headline gain |
|---|---|---|---|---|
| [Choppara 2025](https://doi.org/10.1109/ACCESS.2025.3563487) FLDQN (not read in full) | small/medium/large sets | not stated | not stated | makespan up to 30% |
| [Choppara 2025](https://doi.org/10.1109/access.2025.3539336) healthcare DRL (not read in full) | synthetic scenarios | SimPy | none | makespan up to 30% |
| [Choppara 2024](https://doi.org/10.1109/access.2024.3505546) fuzzy + DRL (not read in full) | not stated | not stated | none | not quantified |
| [Choppara 2025](https://doi.org/10.1109/access.2025.3539606) DDPG (not read in full) | Google Cloud Jobs | SimPy | none | 25–40% |
| [Mahapatra 2024](https://doi.org/10.1109/access.2024.3357122) BLWJAYA (not read in full) | not stated | not stated | none | 6–26% |
| [Mahapatra 2025](https://doi.org/10.1109/access.2025.3563103) DELTa (not read in full) | test cases | not stated | Friedman test | latency 64.59% |
| [Khan 2026](https://doi.org/10.1109/access.2026.3676311) MAADRR (not read in full) | GoCJ traces | CloudSim Plus | none | not quantified |
| [Panwar 2024](https://doi.org/10.1109/access.2024.3421956) RLPRAF (not read in full) | "real-time workloads" | not stated | none | cost 30%, SLA 77.7% |
| [Hossucu 2025](https://doi.org/10.1109/access.2025.3569781) (not read in full) | simulated fog | own | none | precision 28% |
| [Vahabi 2025](https://doi.org/10.1109/ACCESS.2025.3569068) (not read in full) | FaaS invocations | own | not stated | energy 12–45% |

The typical paper in this set uses synthetic or job-size data, a discrete-event simulator and a single reported run, and claims 25–65% gains. Only one reports a statistical test. The plan is above this median on rigour. The risk sits elsewhere: honest gains of a few percent can look small beside 30% headlines. The paper therefore leads with p95 latency and deadline misses at high load, where gaps are larger, and with the regime map as a practical rule for which forecaster to deploy. Because IEEE Access uses binary review, the manuscript must be complete at first submission.

### Hostile-reviewer risks

1. Overlap with FPLB: cite it and state the differences in a table (real per-node traces, personalization, loss factor, study design).
2. ECW is bandwidth load at 1-hour resolution: the within-hour Poisson arrival model needs a sensitivity check.
3. Seasonal-naive may match the neural forecasters: reported either way, since the hypotheses are fixed.
4. Latency gains within seed noise: decided by the paired tests, not by the means.
5. Baselines: include at least one recent federated scheduler alongside DQN.

### Pilot (1–2 hours, threshold written now)

ECW, 50 servers, 3 seeds. Pass only if (a) FedAvg + fine-tune beats seasonal-naive on median per-node MAE by more than the seed SD, and (b) the predictive index cuts p95 latency against least-loaded at the top load level by more than the seed SD. If both fail, the design goes back to Stage 1.

Stage 1 status: REDESIGN until the pilot runs. Stage 3 (journal norms): done at abstract level.
