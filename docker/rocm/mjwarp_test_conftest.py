"""pytest conftest for running AMD-Ecosystem/mujoco_warp's tests on AMD's Warp v1.16.1-amd0.

The fork's test helpers (mujoco_warp/test_data/__init__.py) read `Device.supports_graph_capture` and
`Device.supports_cubql`, which exist in the Warp it was written for (AMD-Ecosystem/warp amd-integration = 1.13.0+amd0)
but not in v1.16.1-amd0. Add them with 1.13's values (always True; `wp.is_cubql_available()`); the helpers then skip
their graph-capture tests on HIP, as the fork intends.

  docker run ... -v "$PWD/docker/rocm/mjwarp_test_conftest.py:/opt/src/mujoco_warp/conftest.py:ro" xgoduck-rocm:0.1 \
    bash -c 'pip install -q pytest==8.4.2 && cd /opt/src/mujoco_warp && python -m pytest -q mujoco_warp/_src/io_test.py ...'
"""

from warp._src.context import Device, is_cubql_available

if not hasattr(Device, "supports_graph_capture"):
    Device.supports_graph_capture = property(lambda self: True)
if not hasattr(Device, "supports_cubql"):
    Device.supports_cubql = property(lambda self: is_cubql_available())
