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

"""GR00T N1.7 model layer, ported from NVIDIA/Isaac-GR00T @ n1.7-release.

``register_model_config`` mirrors upstream ``gr00t/configs/model/__init__.py``
so that the ported ``configuration_gr00t_n1d7.py`` keeps its upstream
``from . import register_model_config`` line byte-for-byte.  Upstream's
auto-import glob over the config directory is deliberately NOT reproduced:
FlagOS-Robo dispatches policies through ``TrainablePolicy._registry`` and does
not build a tyro subcommand union, so eagerly importing every sibling module
would only add import-time side effects.
"""

MODEL_CONFIG_TYPES: dict[str, type] = {}


def register_model_config(shortname: str, configtype: type) -> None:
    """Record an architecture-config dataclass under its upstream shortname."""
    MODEL_CONFIG_TYPES[shortname] = configtype


# ORDER IS LOAD-BEARING: these imports must stay BELOW register_model_config.
# modeling_gr00t_n1_7 -> configuration_gr00t_n1d7 -> `from . import
# register_model_config` re-enters this module while it is still initialising,
# so the name has to be bound before the chain starts.  Moving these lines up
# turns the package into an ImportError at first import.
from flagos_robo.models.vla.gr00t_n1_7.configuration_gr00t_n1_7 import (  # noqa: E402
    Gr00tN17Config,
)
from flagos_robo.models.vla.gr00t_n1_7.modeling_gr00t_n1_7 import Gr00tN17  # noqa: E402

__all__ = ["MODEL_CONFIG_TYPES", "register_model_config", "Gr00tN17Config", "Gr00tN17"]
