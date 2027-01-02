# LaneCut27 — IEEE ICST 2027 SDC Testing Competition (Intra-Scenario Test Case Minimization)

**LaneCut27** is an offline, deterministic, physics-guided discrete-time survival and localization minimizer for the IEEE ICST 2027 Self-Driving Car (SDC) Testing Competition (`tools/minimizers/interface_2027.proto`).

## Architecture Overview

1. **Vectorized Road Physics & Official Geometry Features (`lanecut27/physics.py`)**: Extracts 112 arc-length physical and dual-regime kinematic features per road point, explicitly incorporating BeamNG.tech right-lane inside radius tightening (`R - 2.5m`), curvature-speed buildup with ~7m execution lag, and the official axis-aligned `2m x 2m` vehicle box orientation width (`|cos θ| + |sin θ|`).
2. **3-Head Dense Trajectory Surrogate + Discrete-Time Survival Localizer (`lanecut27/model.py`)**:
   - **Stage 1**: Three LightGBM regressors predict per-point dense out-of-bounds progress (`reg_oob`), lateral margin (`reg_lat`), and signed lateral offset (`reg_signed_lat`) with 39-dim causal/lookahead OOF meta-features.
   - **Stage 2**: Discrete-time survival hazard and conditional localizer decoded via an L1-optimal conditional-median prefix cut.
   - **Stage 3**: Calibrated LightGBM + L2 Logistic Regression ensemble road-level failure gate.
3. **Pretrained + Bounded Online Adaptation**: Ships with a compact `2.87 MB` offline pretrained model (`lanecut27_pretrained_v2.pkl.gz`, trained across 9 SensoDat campaigns / 8,322 real BeamNG.tech executions, strictly disjoint from held-out test sets) and adapts cooperatively within the `Initialize` gRPC stream (~9.7s for 300 executions) using exact Shapely OOB oracle targets (`oob = 0.5`).

## Verified Blind Evaluation (`mt_set_7_*`, 2,864 Unseen Executions)

| Configuration | MinScore | F1 | ROC-AUC | TP-MAE (pts) | TP-MedAE (pts) | @5 pts | @10 pts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official RandomBaseline | 0.2298 | 0.5018 | — | 62.98 | 55.0 | 6.3% | 12.0% |
| MaxCurvature Heuristic | 0.4386 | 0.5287 | — | 37.40 | 20.0 | 20.9% | 33.7% |
| **LaneCut27 v2 (9c Zero-Shot)** | **0.7875** | 0.6830 | **0.8669** | **8.01** | **2.0** | **83.3%** | **90.0%** |
| **LaneCut27 v2 (WarmOnline 3-fold CV)** | 0.7854 | **0.7008** | 0.8669 | 8.55 | **2.0** | 82.0% | 88.9% |

## Quickstart (Docker & Local)

### Docker (Recommended)
```bash
docker build -t lanecut27:icst2027 .
docker run --rm -p 50051:50051 lanecut27:icst2027
```

### Local Python 3.13
```bash
pip install -r requirements.txt
python main.py --port 50051
```

The gRPC server listens on `[::]:50051` by default (configurable via `--port` or `LANECUT27_PORT`) and implements `Name`, `Initialize`, and `Minimize` from `interface_2027.proto`.

## License

MIT License — see `LICENSE.md`.
