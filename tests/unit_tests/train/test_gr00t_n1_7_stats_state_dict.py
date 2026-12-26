# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression: GR00T N1.7 processor-step state_dict with non-numeric stats.

LeRobot ``meta/stats.json`` can carry a ``__fingerprints__`` entry whose values
are sha256 strings. ``state_dict()`` used to call ``torch.as_tensor`` on every
entry and crashed the step-1000 checkpoint save with
``TypeError: can't convert np.ndarray of type numpy.str_``.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
proc = pytest.importorskip("flagos_robo.models.vla.gr00t_n1_7.processor_gr00t_n1_7")


def _stats():
    return {
        "observation.state": {
            "min": np.zeros(8, dtype=np.float32),
            "max": np.ones(8, dtype=np.float64),
            "count": np.array([52042]),
        },
        "action": {"min": [-1.0] * 7, "max": torch.ones(7)},
        "__fingerprints__": {
            "observation.state": np.array("sha256:" + "a" * 64),
            "action": "sha256:" + "b" * 64,
        },
    }


def test_flatten_skips_string_fingerprints():
    flat = proc._flatten_numeric_stats(_stats())
    assert not any(k.startswith("__fingerprints__") for k in flat)
    assert set(flat) == {
        "observation.state.min",
        "observation.state.max",
        "observation.state.count",
        "action.min",
        "action.max",
    }
    assert all(isinstance(v, torch.Tensor) for v in flat.values())
    torch.testing.assert_close(flat["action.min"], torch.full((7,), -1.0, dtype=torch.float64))
    assert flat["observation.state.max"].dtype == torch.float64


def test_flatten_empty():
    assert proc._flatten_numeric_stats(None) == {}
    assert proc._flatten_numeric_stats({}) == {}


@pytest.mark.parametrize(
    "cls_name", ["GrootN17PackInputsStep", "GrootN17ActionUnpackUnnormalizeStep"]
)
def test_step_state_dict_roundtrip(cls_name):
    cls = getattr(proc, cls_name)
    step = cls.__new__(cls)  # avoid constructor side effects; only stats matters
    step.stats = _stats()
    flat = step.state_dict()
    assert "observation.state.min" in flat
    assert not any("__fingerprints__" in k for k in flat)
    step2 = cls.__new__(cls)
    step2.stats = None
    step2.load_state_dict(flat)
    torch.testing.assert_close(step2.stats["action.max".split(".")[0]]["max"], torch.ones(7))
