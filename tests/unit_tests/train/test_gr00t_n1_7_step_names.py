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

"""GR00T N1.7 processor-step name consistency, checked statically.

A step name only works if three independently-written places agree on the
same string:

  R  the ``@ProcessorStepRegistry.register(...)`` names in
     ``processor_gr00t_n1_7.py``
  Y  the ``registry_name`` values in the task yaml
  O  the ``groot_*`` keys of the ``overrides`` dict in the train entrypoint

A typo in any one of them raises ``KeyError`` from the registry only once a
real run reaches pipeline construction, which needs torch and a GPU.  These
tests catch the same mistake with AST + text scanning, so they run anywhere.
"""

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PROC = REPO_ROOT / "flagos_robo/models/vla/gr00t_n1_7/processor_gr00t_n1_7.py"
YAML = REPO_ROOT / "examples/gr00t_n1_7/conf/train/gr00t_n1_7.yaml"
ENTRY = REPO_ROOT / "flagos_robo/train/train_gr00t_n1_7.py"

N17_PREFIX = "groot_n17_"


def _registered_names(path: Path) -> set[str]:
    """String literals passed to ``ProcessorStepRegistry.register`` decorators."""
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            if getattr(dec.func, "attr", None) != "register":
                continue
            for arg in list(dec.args) + [kw.value for kw in dec.keywords]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    found.add(arg.value)
    return found


def _yaml_registry_names(path: Path) -> set[str]:
    return set(re.findall(r"registry_name:\s*([A-Za-z0-9_.]+)", path.read_text()))


def _override_keys(path: Path) -> set[str]:
    """Dict-literal string keys that name a processor step (``groot*``)."""
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and key.value.startswith("groot")
                ):
                    found.add(key.value)
    return found


def test_processor_registers_the_four_n17_steps():
    assert _registered_names(PROC) == {
        "groot_n17_pack_inputs",
        "groot_n17_vlm_encode",
        "groot_n17_vlm_collate",
        "groot_n17_action_unpack_unnormalize",
    }


def test_every_n17_step_the_yaml_asks_for_is_registered():
    asked = {n for n in _yaml_registry_names(YAML) if n.startswith(N17_PREFIX)}
    assert asked, "yaml declares no groot_n17_* steps -- wrong file or renamed prefix"
    assert asked - _registered_names(PROC) == set()


def test_every_n17_step_the_entrypoint_overrides_is_registered():
    asked = {n for n in _override_keys(ENTRY) if n.startswith(N17_PREFIX)}
    assert asked, "entrypoint overrides no groot_n17_* steps"
    assert asked - _registered_names(PROC) == set()


def test_no_n1_5_step_names_leaked_into_n17_config_or_entrypoint():
    """N1.5 names must not survive the copy-and-edit of the N1.5 entrypoint."""
    yaml_groot = {n for n in _yaml_registry_names(YAML) if n.startswith("groot")}
    entry_groot = _override_keys(ENTRY)
    assert {n for n in yaml_groot if not n.startswith(N17_PREFIX)} == set()
    assert {n for n in entry_groot if not n.startswith(N17_PREFIX)} == set()


def test_no_registered_step_is_unused():
    used = {n for n in _yaml_registry_names(YAML) | _override_keys(ENTRY)}
    assert _registered_names(PROC) - used == set()
