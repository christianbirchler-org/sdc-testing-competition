# Public-campaign validation

This is a reproducibility record for the CPU minimizer. The organizer's evaluator returns individual observed and estimated indices. The aggregate metrics below are defined here for diagnostic purposes.

## Data and protocol

Use the [SensoDat Git LFS dump](https://github.com/christianbirchler-org/sensodat/tree/bd8d309b022cc07034252794fb5262fd1069a729/mongodump/sensodat) and [evaluation client](https://github.com/christianbirchler-org/sdc-testing-competition/tree/6fdc775cdce0be16a86786f10178d063de8e312d/tools/minimizers/tool_evaluator). [results.json](results.json) lists both revisions, all BSON SHA-256 values and aggregate results. Match file names exactly, including the final V in 12_freneticV. The BSON data are external to this repository.

| Stage | Campaigns |
| --- | --- |
| Fit at each initialization | 11_frenetic, 866 examples |
| Development, including feature and threshold decisions | 11_frenetic_v, 11_ambiegen, 14_frenetic |
| Evaluation after freezing the learner | 13_frenetic, 13_frenetic_v, 14_ambiegen, 12_freneticV, 15_ambiegen |

All five evaluation campaigns use a risk factor of 1.5, outside fraction 0.5 and maximum speed 120 km/h. Exact vertices and approximate shape profiles were checked against training and development roads. No overlap was detected under that check. For the approximate comparison we used road length and 64 tangent differences with an L2 tolerance of 0.001. The main results retain repeated shapes within the validation campaigns. Removing 14 duplicates changes balanced accuracy from 76.25% to 76.21%.

## Reproduce the service calls

Start the service as described in the [README](../README.md) and install the development requirements in the client environment. Run from the tool directory. Set `CLIENT` to the official directory containing `main.py` and `DATA` to the SensoDat directory holding the BSON files. Use a fresh output directory for each run. The client refuses to overwrite existing files.

~~~sh
mkdir -p scratch
for name in 13_frenetic 13_frenetic_v 14_ambiegen 12_freneticV 15_ambiegen
do
  python benchmarks/roundtrip.py "$CLIENT" "$DATA/campaign_11_frenetic.bson" \
    --test "$DATA/campaign_${name}.bson" --output "scratch/$name.json"
done
~~~

The adapter projects the dump into the fields required by the official client, converts them with its original `_get_SDCTestExecution`, makes real RPCs and calls its unmodified `Evaluator.evaluate` at 0.5. It checks test IDs and index bounds. Labels are calculated from observations rounded by the protobuf wire format. The raw simulator flag disagreed with that geometry on 536 of 4,763 validation cases. Omitting `--test` uses a separate integration split within a single campaign.

Each test campaign starts with a fresh fit on the same 866 examples. The run used Windows x86-64, CPython 3.12, seed 2027 and one BLAS thread. Training time, including stream transport, had a median of 3.44 s over five calls. Median loopback RPC time was 1.75 ms and the 95th percentile 2.99 ms over 4,763 calls. Other tasks shared the host. Client-side reference labeling was excluded from RPC timing. These measurements are environment-specific.

## What the metrics mean

Balanced accuracy averages the true-positive and true-negative rates for detecting a departure. Localized hits require an actual departure and a predicted nonnegative index within five original samples. The denominator includes missed departures. The distance is in vertex indices, so two equal errors can represent different physical distances. Exact matches include correct negative predictions.

| Campaign | Cases | Departures | BendCast balanced accuracy | LightGBM balanced accuracy | BendCast within 5 | BendCast exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 13_frenetic | 959 | 306 | 77.23% | 75.46% | 189 | 570 |
| 13_frenetic_v | 951 | 246 | 80.81% | 73.31% | 147 | 629 |
| 14_ambiegen | 959 | 417 | 74.79% | 75.35% | 266 | 375 |
| 12_freneticV | 942 | 219 | 74.93% | 69.25% | 122 | 637 |
| 15_ambiegen | 952 | 313 | 67.02% | 69.23% | 174 | 367 |
| All rows pooled | 4,763 | 1,501 | 76.25% | 74.14% | 898 | 2,578 |

[LightGBM comparison](BASELINE.md) uses the same train and test campaigns. Among the 1,501 observed departures BendCast localized 208 additional cases within five points and lost 139 cases that the comparison model had localized. The remaining 1,154 cases tied. Excluding undetected events from error statistics would overstate useful localization. Median absolute error among detected events was 2.5 points and the mean was 9.75 points. The long tail matters.

The helper reports the default seed. As a sensitivity check, two further offline fits using seeds 31 and 754 gave pooled balanced accuracies of 76.03% and 76.19%. No trained weights or sample-specific predictions ship with the service.
