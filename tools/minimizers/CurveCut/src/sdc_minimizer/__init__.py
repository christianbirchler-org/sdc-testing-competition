"""CurveCut: our tool for the SDC Testing Competition 2027 (ICST 2027).

Given a road (an ordered list of 2D points), predict the index of the road point
closest to where BeamNG's autopilot first drives out of its lane, or ``-1`` if
the test will pass. The evaluator talks to us over gRPC (see ``server.py``); all
the logic lives in plain Python modules that can be used without gRPC:

* ``domain``     - plain dataclasses (Road, Trajectory, TestExecution)
* ``geometry``   - lane polygon, out-of-bounds check, curvature
* ``strategies`` - the pluggable prediction algorithms
"""

__version__ = "1.2.0"
