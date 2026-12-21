# BendCast runtime provenance

The original competition tool is distributed with `LICENSE.md`. The image preserves the third-party license files supplied in each Python wheel under `/opt/vendor/*.dist-info/` and the base image's Debian notices under `/usr/share/doc/`.

| Runtime input | Source and release | Licensing metadata supplied with the distribution |
| --- | --- | --- |
| Python 3.12.16 on Debian Bookworm slim | [Python](https://www.python.org/downloads/release/python-31216/) · [Docker Official Image](https://hub.docker.com/_/python) · [Debian sources](https://sources.debian.org/) | Python Software Foundation and per-package notices |
| grpcio 1.85.0 | [Source and wheel](https://pypi.org/project/grpcio/1.85.0/#files) | Apache-2.0 |
| NumPy 2.5.4 | [Source and wheel](https://pypi.org/project/numpy/2.5.4/#files) | BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0. The wheel includes further notices for OpenBLAS, LAPACK and compiler support libraries. |
| protobuf 7.36.2 | [Source and wheel](https://pypi.org/project/protobuf/7.36.2/#files) | BSD-3-Clause |
| Shapely 2.2.0 | [Source and wheel](https://pypi.org/project/shapely/2.2.0/#files) | BSD-3-Clause. The bundled [GEOS 3.14.1](https://download.osgeo.org/geos/geos-3.14.1.tar.bz2) shared libraries include a separate LGPL-2.1 notice in `licenses/LICENSE_GEOS`. |
| typing_extensions 4.16.0 | [Source and wheel](https://pypi.org/project/typing-extensions/4.16.0/#files) | PSF-2.0 |

The Dockerfile pins the Linux AMD64 Python image by digest. The file `linux-amd64.lock` fixes the SHA-256 of each PyPI wheel. The gRPC interface originates in the [2027 SDC Testing Competition](https://github.com/christianbirchler-org/sdc-testing-competition/blob/main/tools/minimizers/interface_2027.proto). No SensoDat dataset is bundled.
