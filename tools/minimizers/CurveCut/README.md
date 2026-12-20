# CurveCut

Our tool for the **SDC Testing Competition 2027** (ICST 2027), task: intra-scenario
test minimization. For each road it predicts the index of the road point closest
to where BeamNG's autopilot will first drive out of its lane, or `-1` if the test
will pass. It implements `tools/minimizers/interface_2027.proto` unchanged.
The name says what it does: it finds the curve where the car leaves its lane,
so the test can be cut there.

## Pre-built image

```bash
docker pull ghcr.io/icar0s/curvecut:v1.2.0
docker run --rm --net=host ghcr.io/icar0s/curvecut:v1.2.0   # serves gRPC on port 50051
```

Each version is published once, from the git tag of the same name. `latest`
points to the newest version.

## Build and run

```bash
docker build -t curvecut .                            # from this directory
docker run --rm --net=host curvecut                   # serves gRPC on port 50051
```

Check it with the official evaluator:

```bash
docker run --rm --net=host evaluator-image --tool-uri localhost:50051 name
# name of the tool: CurveCut
```

The image is self-contained and needs **no network access at run time**. This
check runs the server with networking disabled and calls it from inside the
container:

```bash
docker run -d --name sdc-offline --network none curvecut
docker exec sdc-offline python -m sdc_minimizer selfcheck --target localhost:50051
docker rm -f sdc-offline
```

## Configuration

All settings have defaults; override them with `docker run -e NAME=value`.

| Variable            | Default         | Meaning                                                |
|---------------------|-----------------|--------------------------------------------------------|
| `SDC_STRATEGY`      | `conv_stack`    | Prediction strategy (`never_fails`, `random_point`, `max_curvature`, `curve_danger`, `speed_hazard`, `conv_hazard`, `conv_stack`) |
| `SDC_PORT`          | `50051`         | gRPC port                                              |
| `SDC_OOB_THRESHOLD` | `0.5`           | OOB threshold used to label `Initialize` data          |
| `SDC_SEED`          | unset           | Seed for random strategies                             |
| `SDC_LOG_LEVEL`     | `INFO`          | `DEBUG` logs every `Minimize` call                     |

## How it works

* **`Initialize`** receives the executed tests, labels each one with the
  evaluator's own OOB rule (5 m right lane, 2 m × 2 m car box, more than 50 %
  outside), and fits the strategy. It answers `ok=true`; on any error it logs
  the error and answers `ok=false` without crashing.
* **`Minimize`** works with or without `Initialize`. It always answers a valid
  index in `[-1, n-1]`, echoes the `testId`, and answers `-1` on any error.
* **Current strategy (`conv_stack`):** a hazard model over the road points:
  the probability that the car leaves its lane at each point, given that it
  has not left it before. Every point is described by its curve (sharpness,
  entry and exit, S-bends, the straight before it), the curvature around it
  and the car's predicted speed there. Five small 1D convolutional networks,
  which read about 62 points behind and ahead of each point, turn these
  inputs into the probability; their outputs are averaged. `Minimize` answers
  `-1` when the probability that the test fails is below a threshold, and
  otherwise the median of the predicted first exit point.
* **The model is in the image** (`src/sdc_minimizer/models/conv_hazard.npz`,
  2.4 MB): the networks' weights and the speed model their inputs need. The
  networks run in numpy, on the CPU, in about 11 ms per road. They were
  trained once, before the submission, on 30,628 roads of 34 SensoDat
  collections other than `campaign_11_frenetic` (Frenetic, FreneticV and
  AmbieGen roads, all run with risk factor 1.5 and 120 km/h), and never on
  `campaign_11_frenetic`. The training code is in the development repository,
  [Icar0S/SDC-Testing-Competition-2027](https://github.com/Icar0S/SDC-Testing-Competition-2027)
  (`experiments/path8_sequence_model.py`).
* **`Initialize` corrects the pass/fail decision for the campaign.** The
  networks never saw the tests `Initialize` streams. From those tests the tool
  fits a second, simpler hazard model, `speed_hazard`: a speed model of the
  recorded trajectories, then a logistic hazard model. A logistic regression
  of each test's outcome on both models' probability of failing (three
  numbers) gives the probability `Minimize` compares with a threshold. The
  threshold is where the streamed tests fail half of the time. The networks
  alone still choose the answer's road point. With the second model,
  `Initialize` on 866 tests takes about 18 s (13 s without it); an answer
  takes about 11 ms either way.
* **Without `Initialize`**, or with fewer than 10 failing or 10 passing tests,
  the networks decide alone, with a built-in threshold chosen on the 866 tests
  of `campaign_11_frenetic`. They also decide alone when the second model
  gets no positive weight.
* **Other OOB thresholds:** the networks learned the labels at 0.5. With
  `SDC_OOB_THRESHOLD` set to another value, the tool uses `speed_hazard`,
  which learns everything from the `Initialize` tests: a speed model of the
  recorded trajectories, then a logistic hazard model.
* **The road start:** where a road runs back over its own start, the
  evaluator's lane polygon (a one-sided buffer of the centre line) can leave
  out the start of the lane, so the car starts out of bounds. The tool checks
  this with the evaluator's own geometry and then answers the road point
  nearest to the car's start. One more input marks roads whose later part
  passes just behind the start, where the car sometimes rolls back off it.

The image is based on `python:3.12.16-slim-trixie`, pinned by digest, and
installs hash-pinned dependencies (`requirements.lock`). It runs as a non-root
user and uses no GPU and no machine-learning framework: numpy only.

## Source and license

Source code layout: `src/sdc_minimizer/`, the Python package, which keeps its
working name (`server.py` is the gRPC entry point, `strategies/` holds the
algorithms). Development happens in
[Icar0S/SDC-Testing-Competition-2027](https://github.com/Icar0S/SDC-Testing-Competition-2027),
which also contains the evaluation harness, the experiments and the
documentation.

License: GPL-3.0-or-later, see [LICENSE.md](LICENSE.md); the image carries a
copy in `/app/LICENSE.md`. It is the license of the competition repository,
whose `interface_2027.proto` generates the stubs in
`src/sdc_minimizer/generated/`. Copyright (C) 2026 the CurveCut authors.

## Authors

* Icaro Santos de Oliveira, Universidade Estadual do Ceará (UECE), Brazil,
  icaro.santos@aluno.uece.br
* Ismayle Santos, Universidade Estadual do Ceará (UECE), Brazil,
  ismayle.santos@uece.br

Contact for the tool: Icaro Santos de Oliveira, icarooliveira.santos23@gmail.com.
