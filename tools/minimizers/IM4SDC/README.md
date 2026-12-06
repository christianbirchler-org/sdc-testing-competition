# IM4SDC: Intra-scenario Minimizer for Self-Driving Cars

`IM4SDC` is an intra-scenario test case minimization tool developed for the ICST 2027 Self-Driving Car (SDC) Testing Competition. Given a simulation road test case (2D centerline road points), `IM4SDC` predicts whether the ego vehicle (BeamNG.tech autopilot) will leave the permitted right lane (out-of-bounds, OOB) and localizes the earliest road point where the OOB violation occurs (`-1` if the vehicle remains in-lane).

## Pre-built Docker Image

Pre-built `linux/amd64` container image (offline-ready, no internet access required at runtime):

```bash
docker pull ghcr.io/zzhousx/im4sdc:latest
```

## Approach Overview

1. **Sampling-Invariant Road Geometry & 1D BeamNG Kinematics (`geometry.py`)**
   - Resamples arbitrary generator polylines onto a uniform 1 m arc-length grid (PCHIP interpolation) to normalize point-spacing differences across test generators (`frenetic`, `frenetic_v`, `ambiegen`).
   - Extracts 76 per-meter physics and geometry channels: right-lane asymmetric effective curvature (`buffer(-5, single_sided=True)`), right-edge geometric pinch risk, multi-scale lookback/lookahead curvature envelopes, curvature derivatives (steering jerk), S-curve/chicane intensity, and three 1D vehicle speed and damped lateral-drift profiles (covering BeamNG ETK800 acceleration `a_acc=3.2 m/s²`, RF=1.5 planner, and myopic braking) to model post-apex lateral drift lag.
2. **3-Fold Multi-Threshold Deep Sequence Ensemble (`artifacts/im4sdc_seq_v3_tf.onnx`, 16.5 MB)**
   - Backbone: Multi-scale Squeeze-and-Excitation Dilated 1D-ResConv (`d=1, 2, 4, 8`) + 2-layer Pre-Norm Multi-Head Self-Attention Transformer + Bidirectional GRU + 4-head Attention Pooling.
   - Multi-Task & Multi-Threshold Supervision: Trained on 25,782 SensoDat roads across `ambiegen`, `frenetic`, and `frenetic_v` with discrete-time survival NLL, inverse-square KL, differentiable expected inverse-index reward, and simultaneous `oob = 0.50 / 0.35 / 0.25` output heads.
   - Bayes-Optimal Decoding: Maps 1 m grid survival and localization distributions back onto original road points and selects $\arg\max_k \sum_i p_i \left(\frac{0.65}{1+|i-k|} + \frac{0.35}{1+|s_i-s_k|/5}\right)$.
   - Runs ONNX inference on the CPU using the model and metadata bundled in the image.
3. **Alarm Calibration (`Initialize` RPC)**
   - Uses the official right-lane buffer and the first trajectory frame whose out-of-lane area fraction exceeds the configured cutoff. The default cutoff is `0.50`.
   - Fits the alarm probability threshold from at most 240 historical executions at that fixed OOB cutoff. Empty or undersized histories restore the pretrained alarm threshold. A failed initialization returns `ok=false` and retains the last committed threshold.

## Local Validation on 6,492 Held-Out SensoDat Roads

The table uses the pretrained alarm thresholds and a geometry-group holdout spanning three generators.

| Method | OOB=0.50 F1 | Balanced Acc | Safe FPR | OOB Inv-Idx `1/(1+\|Δi\|)` | Exact Hit | ±1 Pt Hit | Median Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official Random Baseline | 0.468 | 49.8% | 99.7% | 0.046 | 0.35% | 1.5% | 50.90 m |
| **IM4SDC** | **0.759** | **83.3%** | **14.2%** | **0.435** | **21.3%** | **51.5%** | **1.01 m (1.0 pt)** |

Multi-OOB robustness on the same 6,492 holdout roads: `oob=0.35` achieves F1 = 0.892 (median error 1.08 m); `oob=0.25` achieves F1 = 0.931 (median error 1.08 m).

## Container

Build the `linux/amd64` image from this directory. The container requires no network access at runtime other than the connection to the gRPC client.

```bash
docker build --platform linux/amd64 -t im4sdc-image:submission .
docker network create --internal im4sdc-check
docker run --rm -d --name im4sdc-server --network im4sdc-check im4sdc-image:submission
docker build --platform linux/amd64 -t im4sdc-evaluator ../tool_evaluator
docker run --rm --network im4sdc-check im4sdc-evaluator --tool-uri im4sdc-server:50051 name
docker stop im4sdc-server
docker network rm im4sdc-check
```

`Minimize` returns the zero-based position in the original `roadPoints` list or `-1` when the predicted risk is below the alarm threshold. Degenerate and non-finite roads return `INVALID_ARGUMENT`. Model failures return `INTERNAL`, and missing model files prevent startup.

If the evaluator uses a different supported OOB cutoff, set `IM4SDC_OOB_THRESHOLD` to `0.35` or `0.25` when starting the container. Leave it at `0.50` for the default evaluation.

## License

Released under the [MIT License](LICENSE.md).
