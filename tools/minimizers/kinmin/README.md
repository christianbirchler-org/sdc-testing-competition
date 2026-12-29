# KinMin

**Physics-Informed Kinematic-Survival Intra-Scenario Test Minimizer for Self-Driving Cars**

Submitted to the **IEEE ICST 2027 Self-Driving Cars (SDC) Testing Competition** (Test Case Minimization Track).

- **Author:** Junhao Chen ([@yisuanwang](https://github.com/yisuanwang))
- **Affiliation:** Tsinghua Shenzhen International Graduate School (SIGS), Tsinghua University
- **Contact:** `junhao-c24@mails.tsinghua.edu.cn`
- **Homepage:** https://yisuanwang.github.io/
- **License:** MIT ([LICENSE.md](LICENSE.md))

---

## Method Overview

In BeamNG.tech (risk factor 1.5, max speed 120 km/h, 5 m right-hand lane), an out-of-bounds (OOB) failure is a **causal first-passage event** governed by lane geometry asymmetry, approach velocity buildup, finite-horizon braking, and steering dynamics. **KinMin** combines an arc-length-invariant vehicle-physics feature engine with a three-stage learned survival architecture and optional online adaptation through the competition's `Initialize` RPC:

1. **Arc-Length-Invariant Vehicle Physics (`features.py`):**
   - Resamples arbitrary road polylines onto a uniform 1 m arc-length grid (invariant to waypoint count and spacing).
   - Computes exact right-lane effective curvature $\kappa_{\text{lane}}(s) = \kappa(s) / \max(0.15, 1 + 2.5\,\kappa(s))$ to capture right-turn inner-radius tightening and lane-buffer pinch risk.
   - Integrates forward-backward kinematic speed envelopes with finite braking lookahead horizons ($v_{\text{rf15}}, v_{\text{fast}}, v_{\text{approach}}$), yielding signed lateral acceleration demand $v^2 \kappa_{\text{lane}}$, braking energy deficits, and steering-rate demands.
   - Simulates a causal 2-DOF spatial lateral-tracking ODE (understeer drift) alongside geometric pure-pursuit lookahead chord sagitta (capturing aggressive RF=1.5 corner-cutting), augmented with multi-scale causal lookback, preview, S-curve chicane, and cumulative prior-exposure features.

2. **Three-Stage Excursion + Discrete-Time First-Passage Survival (`model.py`):**
   - **Stage 1 (Dense Continuous Excursion Regression):** Three CPU `HistGradientBoostingRegressor` models predict continuous per-point OOB area ratio $\hat{u}(i)$ and directional left/right lane-boundary excursions across all observed road points up to simulation termination.
   - **Stage 2 (Right-Censored Discrete-Time Survival):** A `HistGradientBoostingClassifier` predicts per-point first-passage hazard $h_i$ strictly censoring road points after an observed failure, producing exact first-passage probabilities $p_i = h_i \prod_{j < i}(1 - h_j)$ and road failure probability $P_{\text{surv}}(\text{FAIL}) = 1 - \prod_j (1 - h_j)$.
   - **Stage 3 (Road-Level Calibrator & Window-Mode Decoder):** An out-of-fold calibrated gradient-boosting + logistic ensemble decides PASS (`-1`) vs. FAIL (`>= 0`). On predicted failures, a Bayes-optimal window-mode decoder locates the road point maximizing posterior first-passage mass within a local tolerance neighborhood.

3. **Offline Prior + Online `Initialize` Adaptation (`AdaptiveKinMin`):**
   - Ships a compact pre-trained model (`kinmin_model.joblib`, CPU-only, zero runtime network access) trained across multiple SensoDat campaigns (`frenetic`, `ambiegen`, `frenetic_v`).
   - When `Initialize(stream SDCTestExecution)` streams executed trajectories, KinMin computes exact official OOB targets, automatically infers potential OOB-threshold shifts (e.g., 50% $\rightarrow$ 30%) from `(trajectory, hasFailed)` agreement, fits a fast online model, and blends it with the pre-trained prior via Bayesian shrinkage.

---

## Experimental Evaluation (SensoDat, BeamNG RF=1.5, 120 km/h)

Evaluated using exact official `tool_evaluator` OOB ground-truth labeling (`oob=0.5`, right-lane 5 m buffer, 2 m $\times$ 2 m car box) across 3,734 disjoint real BeamNG.tech test executions spanning 4 SensoDat campaigns (`campaign_11_frenetic`, `campaign_11_ambiegen`, `campaign_11_frenetic_v`, `campaign_12_frenetic`), with strict road-hash grouping (`StratifiedGroupKFold`, zero train/validation road overlap).

### 1. 5-Fold Group-Stratified Cross-Validation

| Benchmark & Method | Bin Acc | Bin F1 | Bal Acc | MAE (pts) | MedAE (pts) | Hit@5 | Hit@10 | Hit@15 | Joint@15 | Unified Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **campaign_11_frenetic (n=862)** — Random Baseline | 0.3462 | 0.5118 | 0.5000 | 63.79 | 56.1 | 0.057 | 0.108 | 0.156 | 0.0570 | 0.7648 |
| **campaign_11_frenetic (n=862)** — Physics Heuristic | 0.3445 | 0.5125 | 0.5000 | 32.82 | 16.0 | 0.236 | 0.360 | 0.492 | 0.1694 | 0.7129 |
| **campaign_11_frenetic (n=862)** — Ablation (Stage-1 Peak Only) | 0.6845 | 0.6047 | 0.6882 | 35.43 | 18.5 | 0.337 | 0.418 | 0.471 | 0.5568 | 0.3589 |
| **campaign_11_frenetic (n=862)** — **KinMin (Full)** | **0.6845** | **0.6047** | **0.6882** | **16.42** | **3.0** | **0.615** | **0.740** | **0.779** | **0.6311** | **0.3357** |
| **All 4 Campaigns Pooled (n=3,734)** — Random Baseline | 0.3375 | 0.5023 | 0.4997 | 63.57 | 55.6 | 0.057 | 0.108 | 0.155 | 0.0550 | 0.7704 |
| **All 4 Campaigns Pooled (n=3,734)** — Physics Heuristic | 0.3366 | 0.5033 | 0.5004 | 32.14 | 17.0 | 0.222 | 0.355 | 0.475 | 0.1601 | 0.7182 |
| **All 4 Campaigns Pooled (n=3,734)** — Ablation (Stage-1 Peak Only) | 0.7488 | 0.6444 | 0.7311 | 31.00 | 17.0 | 0.331 | 0.415 | 0.479 | 0.6302 | 0.2870 |
| **All 4 Campaigns Pooled (n=3,734)** — **KinMin (Full)** | **0.7488** | **0.6444** | **0.7311** | **11.69** | **3.0** | **0.698** | **0.805** | **0.828** | **0.7097** | **0.2647** |

### 2. Strict Leave-One-Campaign-Out (LOCO) Zero-Shot Cross-Generator Evaluation

| Held-Out Unseen Campaign | Method | Bin Acc | Bin F1 | MAE (pts) | MedAE (pts) | Hit@10 | Hit@15 | Joint@15 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `campaign_11_frenetic` (n=862) | Random Baseline | 0.3462 | 0.5118 | 63.79 | 56.1 | 0.108 | 0.156 | 0.0570 |
| `campaign_11_frenetic` (n=862) | **KinMin Zero-Shot** | **0.7390** | **0.5975** | **10.19** | **3.0** | **0.814** | **0.850** | **0.7100** |
| `campaign_11_ambiegen` (n=973) | Random Baseline | 0.4627 | 0.6313 | 63.23 | 55.7 | 0.098 | 0.148 | 0.0708 |
| `campaign_11_ambiegen` (n=973) | **KinMin Zero-Shot** | **0.7133** | **0.6951** | **13.14** | **3.0** | **0.792** | **0.830** | **0.6578** |
| `campaign_11_frenetic_v` (n=951) | Random Baseline | 0.3166 | 0.4780 | 63.16 | 54.7 | 0.105 | 0.153 | 0.0515 |
| `campaign_11_frenetic_v` (n=951) | **KinMin Zero-Shot** | **0.7708** | **0.5587** | **12.88** | **4.0** | **0.710** | **0.812** | **0.7434** |
| `campaign_12_frenetic` (n=948) | Random Baseline | 0.2235 | 0.3610 | 63.24 | 55.0 | 0.118 | 0.161 | 0.0395 |
| `campaign_12_frenetic` (n=948) | **KinMin Zero-Shot** | **0.6846** | **0.5170** | **13.99** | **4.0** | **0.787** | **0.819** | **0.6540** |

### 3. OOB Threshold Shift Adaptation (`oob=0.5` $\rightarrow$ `oob=0.3`, `campaign_11_frenetic`)

| Method | Bin Acc | Bin F1 | Bal Acc | MAE (pts) | MedAE (pts) | Hit@10 | Joint@15 | Capture (41-pt win) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Baseline | 0.6921 | 0.8176 | 0.5004 | 62.56 | 55.0 | 0.109 | 0.1121 | 0.209 |
| Unadapted `oob=0.5` Model | 0.4838 | 0.4317 | 0.6110 | 23.99 | 5.0 | 0.657 | 0.4246 | 0.221 |
| **KinMin Online-Adapted (`oob=0.3`)** | **0.7854** | **0.8544** | **0.7078** | **14.38** | **3.0** | **0.773** | **0.6578** | **0.741** |

*Metric definitions:* `MAE`/`MedAE`/`Hit@k` measure localization error `|pred - obs|` in road points on true-positive failing tests; `Joint@15` scores exact match on PASS (`-1`) and `|pred - obs| <= 15` on FAIL across all tests; `Unified Err` assigns 0 on true PASS, `|pred - obs| / N` on localized FAIL, and 1.0 penalty on FP/FN.

### 4. Live Docker Container gRPC Benchmark (100% Unseen `campaign_13_frenetic`, Official `Evaluator`)

Evaluated over live gRPC against the built Docker container (`kinmin-minimizer:latest`, 419 MB image, verified offline startup with `--network none`, peak RSS 168 MiB under `--memory 1g --cpus 2`) using the unmodified `tools/minimizers/tool_evaluator/main.py::Evaluator.evaluate()` (`oob=0.5`) on 300 unseen test cases from `campaign_13_frenetic` (0 road overlap with all training campaigns):

| Live gRPC Tool | `Initialize` | `Minimize` p50 / p95 | Bin Acc | Bin F1 | Bal Acc | MAE (pts) | MedAE (pts) | Hit@10 | Hit@15 | Joint@15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_baseline_tool_python` | — | 0.67 / 1.06 ms | 0.3433 | 0.5112 | 0.4952 | 65.32 | 51.0 | 0.107 | 0.146 | 0.0500 |
| **KinMin (Docker, Zero-Shot)** | — | 16.84 / 22.67 ms | **0.7367** | 0.5683 | 0.6811 | 17.54 | 4.0 | 0.731 | 0.750 | **0.6933** |
| **KinMin (Docker, `Initialize(200)`)** | 8.89 s | 21.18 / 28.71 ms | 0.7233 | **0.6210** | **0.7213** | **12.90** | **3.0** | **0.765** | **0.809** | 0.6800 |

---

## Build and Run (Docker)

KinMin runs fully offline (CPU-only, no internet access required at runtime) and binds port `50051` by default to match `tools/minimizers/tool_evaluator`.

```bash
cd tools/minimizers/kinmin
docker build -t kinmin-minimizer .
docker run --rm --name kinmin-container -t --net=host kinmin-minimizer
```

Optional custom port:

```bash
docker run --rm --name kinmin-container -t -p 50051:50051 kinmin-minimizer -p 50051
```

Verify gRPC connectivity with the official `tool_evaluator`:

```bash
docker run --rm --name evaluator-container -t --net=host evaluator-image --tool-uri localhost:50051 name
# Expected output: name of the tool: KinMin
```

> **Docker image:** Built directly from this `Dockerfile` (`docker build -t kinmin-minimizer .`); pre-built image will be published at `ghcr.io/yisuanwang/kinmin-sdc-2027:latest` for PR evaluation.

---

## Project Structure

```text
kinmin/
├── main.py                     # gRPC server (CompetitionTool: Name, Initialize, Minimize)
├── features.py                 # Arc-length-invariant physics, speed envelope, and lateral dynamics
├── model.py                    # 3-stage excursion + right-censored survival model & online adaptation
├── kinmin_model.joblib         # Compact pre-trained multi-campaign model artifact
├── interface_2027_pb2.py       # Generated protobuf stubs from interface_2027.proto
├── interface_2027_pb2.pyi      # Type stubs for interface_2027.proto
├── interface_2027_pb2_grpc.py  # Generated gRPC servicer/stub classes
├── requirements.txt            # Pinned CPU-only Python dependencies
├── Dockerfile                  # Self-contained offline-ready container image (python:3.13-slim-bookworm)
├── LICENSE.md                  # MIT License
└── README.md                   # Documentation and benchmark results
```
