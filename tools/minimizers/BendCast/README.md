# BendCast

A CPU minimizer for the [2027 SDC Testing Competition](https://github.com/christianbirchler-org/sdc-testing-competition/blob/main/competitions/2027.md). Given an ordered road, predict the index nearest the first simulated lane departure. Return `-1` when no departure is predicted. This research tool operates on simulated regression tests only.

[Prebuilt image and checksum](https://github.com/plasticmemories-0823/bendcast/releases/tag/v1.0.0) · [Local evaluation](benchmarks/README.md) · [Build details](packaging/README.md)

## Run the offline image

Download [the compressed Linux amd64 image](https://github.com/plasticmemories-0823/bendcast/releases/download/v1.0.0/bendcast-1.0.0-linux-amd64.tar.gz) and [the SHA-256 file](https://github.com/plasticmemories-0823/bendcast/releases/download/v1.0.0/bendcast-1.0.0-linux-amd64.tar.gz.sha256). From the download directory run

~~~sh
sha256sum -c bendcast-1.0.0-linux-amd64.tar.gz.sha256
docker load -i bendcast-1.0.0-linux-amd64.tar.gz
docker run --rm --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  -p 127.0.0.1:50051:50051 bendcast:1.0.0
~~~

The archive contains a non-root gRPC service with the learner, generated stubs and fixed dependencies. No GPU, credentials, training data, pretrained weights, persistent volume or model downloads are required. The service uses the competition's unauthenticated protocol. Keep it on an isolated evaluator network or the loopback interface.

From the official `tool_evaluator` directory, after installing its requirements, check the connection with

~~~sh
python main.py --tool-uri 127.0.0.1:50051 name
~~~

The name is `BendCast`. The evaluator can now call `Initialize` with a stream of executions, then `Minimize` with each road. On Linux with host networking, the competition's default `localhost:50051` works as well.

## How the prediction works

1. **Reconstruct the target.** The public evaluator places a 2 by 2 square on each simulated trajectory point and compares it with a five-unit right lane. Once the outside fraction exceeds 0.5, select the nearest original road vertex. On the 866 public training examples this disagreed with the recorded pass/fail bit 73 times.
2. **Model a first event.** Resample each road by arc length. Encode changes in heading at several scales, distances to endpoints and bend sequences. Learn two conditional risks, one for each side of the lane. A soft label around the first observed event reduces the influence of resampling. Stations after termination lose their exposure weight so they do not count as uneventful driving.
3. **Learn from traces, predict from roads.** A compact NumPy network shares its representation with four auxiliary motion targets during training. The motion head is discarded after fitting. At inference the model sees only the ordered road coordinates. The server echoes the test ID after prediction.
4. **Return an original point.** Weight each station's hazard by survival to that point. Smooth the first-event mass, interpolate around its peak and map back to an original vertex. Require both route-level and local support through a blended score with a fixed 0.38 threshold. This score is uncalibrated.

Initialization keeps a bounded sample of complete executions. With fewer than 32 usable examples or fewer than four examples in either outcome class, prediction falls back to a geometry heuristic. A failed initialization leaves the last complete model in service.

## Local validation

On five public campaigns held out during model selection, 4,763 predictions from the gRPC service matched the offline learner point for point. The official evaluator calculated each reference index. The following summaries are local diagnostics. The contest organizers determine the official ranking.

| Method | Balanced detection accuracy | Within 5 points on all 1,501 departures | Exact index or correct −1 on all 4,763 |
| --- | ---: | ---: | ---: |
| Always −1 | 50.00% | 0 | 68.49% |
| LightGBM comparison | 74.14% | 829 | 52.68% |
| BendCast | 76.25% | 898 | 54.13% |

BendCast detects 1,164 of 1,501 departures and correctly returns −1 on 2,445 of 3,262 in-lane examples. Among the 1,164 detected departures, the median absolute index error is 2.5 and 133 predictions hit exactly. Both learned methods lose to always returning −1 on the exact-match metric, which rewards correct negatives heavily. BendCast trails LightGBM on balanced detection accuracy in both held-out AmbieGen campaigns. Simulator configuration and sampling density limit transfer.

## Source setup

Use CPython 3.12 and an isolated environment. Commands run from the directory containing this file.

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. interface_2027.proto
python -m unittest discover -s tests -v
python -m unittest discover -s learner/tests -v
python -B server.py --host 127.0.0.1 --port 50051
~~~

For a source Docker build, run `docker build --platform linux/amd64 -t bendcast:1.0.0 .`. To validate without MongoDB, see [replaying public BSON](benchmarks/README.md).

## Credit

The [gRPC schema and evaluator](https://github.com/christianbirchler-org/sdc-testing-competition/tree/6fdc775cdce0be16a86786f10178d063de8e312d/tools/minimizers) come from the SDC Testing Competition. Stubs were generated using grpcio-tools 1.85.0. Development used public [SensoDat](https://doi.org/10.1145/3643991.3644891) simulated executions. No dataset files are included.

Submitted by infinity0823 (@plasticmemories-0823). OpenAI Codex generated the implementation, ran the local experiments and prepared this documentation. Original code is distributed under [GPL-3.0-or-later](LICENSE.md). See [third-party dependencies](packaging/DEPENDENCIES.md).
