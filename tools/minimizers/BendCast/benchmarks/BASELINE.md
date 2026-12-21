# Comparing two first-departure models

This is a development experiment on simulated road tests. The competition evaluator returns an observed index and a predicted index. The summaries below are local diagnostics. No competition ranking or real-world vehicle claim follows from them.

## Reproduce the tree comparator

The [independent LightGBM script](lgb_baseline.py) reads SensoDat BSON locally. It never contacts the service. LightGBM, SciPy and PyMongo are unnecessary for serving BendCast. Use a separate environment for this experiment. The tested versions were CPython 3.12.14 on Windows x64 and the packages pinned below. On Linux, the LightGBM wheel also needs the system OpenMP runtime.

```sh
python3.12 -m venv .venv-lgb
. .venv-lgb/bin/activate
python -m pip install numpy==2.5.4 scipy==1.18.1 shapely==2.2.0 \
  pymongo==4.20.3 dnspython==2.9.2 lightgbm==4.7.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Download the full Git LFS files in [SensoDat at bd8d309](https://github.com/christianbirchler-org/sensodat/tree/bd8d309b022cc07034252794fb5262fd1069a729/mongodump/sensodat). A pointer file is insufficient. See the [dataset authors and license](https://github.com/christianbirchler-org/sensodat/blob/bd8d309b022cc07034252794fb5262fd1069a729/README.md). Set `BSON` to the downloaded `mongodump/sensodat` directory. Run from the BendCast project root.

```sh
python benchmarks/lgb_baseline.py "$BSON/campaign_11_frenetic.bson" \
  --test "$BSON/campaign_13_frenetic.bson" \
         "$BSON/campaign_13_frenetic_v.bson" \
         "$BSON/campaign_14_ambiegen.bson" \
         "$BSON/campaign_12_freneticV.bson" \
         "$BSON/campaign_15_ambiegen.bson" \
  --output lgb-summary.json
```

The output contains aggregate counts only. The command checks for exact overlap with training roads and refuses to overwrite an existing report. Small numerical differences between builds or CPU platforms may affect predictions.

For BendCast, start the server with the project dependencies and follow [the gRPC round-trip script](roundtrip.py). Set `EVALUATOR` to the official checkout's `tools/minimizers/tool_evaluator` directory. Use each test campaign above in turn with a new output path.

```sh
python benchmarks/roundtrip.py "$EVALUATOR" "$BSON/campaign_11_frenetic.bson" \
  --test "$BSON/campaign_13_frenetic.bson" --output run-13-frenetic.json
```

The round-trip script stores individual cases locally and invokes the upstream evaluator. To reconstruct pooled percentages, add the per-campaign counts before dividing.

## Shared data and targets

Training used only the 866 executions in `campaign_11_frenetic`. Model and threshold choices used three additional campaigns for development, `11_frenetic_v`, `11_ambiegen` and `14_frenetic`. The five evaluation campaigns were held back until the learner source was fixed. All use risk factor 1.5, OOB threshold 0.5 and maximum speed 120.

Both methods round coordinates through float32 to match protobuf. Following the [2027 evaluator](https://github.com/christianbirchler-org/sdc-testing-competition/blob/6fdc775cdce0be16a86786f10178d063de8e312d/tools/minimizers/tool_evaluator/main.py), build a five-unit lane on the right of the directed road. The first axis-aligned 2 × 2 car box with strictly more than half its area outside the lane determines the label. Use the closest original road vertex, or `-1` when the trace stays inside. The SensoDat failure flag disagreed with this construction on 73 of 866 training traces. Only road geometry enters prediction.

For the reported split, a separate audit found no exact road overlap or near-identical shape between the five held-out campaigns and the training or development campaigns. The shape signature combines length and 64 resampled tangent angles relative to the initial heading, using a Euclidean tolerance of 0.001. Removing 14 shapes repeated within the held-out campaigns changed BendCast's balanced accuracy from 76.25% to 76.21% over 4,749 runs. Related roads and shared generators can still correlate outcomes.

## How predictions differ

**LightGBM** computes 61 features at approximately two-unit intervals along the centerline. These include signed turns, changes in curvature and variation across several windows. A Gaussian of width 3 spreads the first observed event over nearby stations. Each target is the conditional event mass given remaining exposure. Exposure weights fall after the event. The learner fits 80 single-threaded cross-entropy rounds with at most 15 leaves and drops stations with less than 0.02 remaining exposure. The full settings are in `PARAMETERS`. It predicts `-1` if cumulative event mass is below 0.40. Otherwise, a smoothed first-event peak selects the nearest original vertex.

**BendCast** approximates distance along the right-hand lane by adding 2.5 times each heading increment to the centerline distance increment, with a lower bound on the resulting step. A 64-unit shared layer predicts two directional hazards. Training traces additionally supervise lateral offset, absolute offset, offset change and advance per observation. The four auxiliary outputs are discarded after training. Curvature windows and two acceleration/braking envelopes are features of the route. They do not describe a calibrated vehicle.

The first-event mass at a station equals its hazard times the survival up to that point. BendCast smooths the mass, interpolates the peak with a local parabola, then maps the result to the nearest original vertex. Its uncalibrated score averages the cumulative event mass and the mass within two model stations of the selected peak. A score below 0.38 predicts `-1`. Empty traces are skipped. With fewer than 32 usable examples, fewer than four examples of either class, or no initialization, the service falls back to turn strength. A degenerate polyline returns `-1`.

## Frozen comparison

The following results used direct Python inference in BSON order. Balanced accuracy averages the true-positive and true-negative rates. The ±5 measure divides the number of detected events localized within five original vertices by **all** observed departures, including misses. Exact accuracy counts an in-lane example as correct only if the answer is `-1`, and a departure only if its index matches exactly.

| Test campaign | Runs | Departures | Trees balanced | BendCast balanced | Trees ±5 | BendCast ±5 |
|---|---:|---:|---:|---:|---:|---:|
| 13_frenetic | 959 | 306 | 75.46% | 77.23% | 169 | 189 |
| 13_frenetic_v | 951 | 246 | 73.31% | 80.81% | 104 | 147 |
| 14_ambiegen | 959 | 417 | 75.35% | 74.79% | 254 | 266 |
| 12_freneticV | 942 | 219 | 69.25% | 74.93% | 100 | 122 |
| 15_ambiegen | 952 | 313 | 69.23% | 67.02% | 202 | 174 |
| **Pooled** | **4,763** | **1,501** | **74.14%** | **76.25%** | **829** | **898** |

| Method | True positives | True negatives | Event F1 | ±5 of all departures | Strict exact |
|---|---:|---:|---:|---:|---:|
| Always return −1 | 0 | 3,262 | 0% | 0% | 68.49% |
| LightGBM | 1,126 | 2,390 | 64.36% | 55.23% | 52.68% |
| BendCast, seed 2027 | 1,164 | 2,445 | 66.86% | 59.83% | 54.13% |

Always returning `-1` wins on strict exact accuracy in this comparison while missing every departure. Among BendCast's 1,164 true positives, only 133 matched the exact index. Their median absolute error was 2.5 vertices and their mean was 9.75. Selecting the wrong bend can cause a large error. The tree comparator had higher balanced accuracy on both AmbieGen campaigns. The difference in pooled ±5 hits comprises 208 events localized only by BendCast and 139 localized only by the tree comparator.

The other two preselected BendCast training seeds, 31 and 754, gave pooled detection balanced accuracies of 76.03% and 76.19%. No test traces, fitted weights or per-example predictions are needed in the runtime package.
