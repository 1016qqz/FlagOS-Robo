# Adapted from https://github.com/huggingface/lerobot/blob/main/src/lerobot/processor/relative_action_processor.py

#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""Register the relative/absolute action steps for checkpoint compatibility.

Upstream LeRobot added these steps after the snapshot this package was
migrated from (see the "Copied from" note in ``__init__.py``); checkpoints
saved by newer revisions, e.g. ``pi0_base``, reference them in their saved
processor JSON and failed to load with "not found in registry". Those
checkpoints ship the steps with ``"enabled": false`` -- a pass-through -- so
only that state is supported here. The conversion itself (state caching,
action-queue anchoring) is not ported; ``enabled=True`` raises
``NotImplementedError``.
"""

from dataclasses import dataclass, field
from typing import Any

from flagos_robo.models.configs.types import PipelineFeatureType, PolicyFeature

from .core import EnvTransition
from .pipeline import ProcessorStep, ProcessorStepRegistry


@ProcessorStepRegistry.register("relative_actions_processor")
@dataclass
class RelativeActionsProcessorStep(ProcessorStep):
    """Disabled-state pass-through for upstream's relative-actions step (see module docstring).

    ``exclude_joints`` and ``action_names`` are accepted for config
    compatibility with upstream checkpoints and unused while disabled.
    """

    enabled: bool = False
    exclude_joints: list[str] = field(default_factory=list)
    action_names: list[str] | None = None

    def __post_init__(self):
        self._check_disabled()

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        # enabled is a plain dataclass field and can be flipped after
        # construction, so the guard must run on every call, not only in __post_init__.
        self._check_disabled()
        return transition

    def _check_disabled(self) -> None:
        if self.enabled:
            raise NotImplementedError(
                f"{type(self).__name__} supports 'enabled: false' only; "
                "the action conversion is not implemented in FlagOS-Robo."
            )

    def get_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "exclude_joints": self.exclude_joints,
            "action_names": self.action_names,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register("absolute_actions_processor")
@dataclass
class AbsoluteActionsProcessorStep(ProcessorStep):
    """Disabled-state pass-through for upstream's absolute-actions step (see module docstring)."""

    enabled: bool = False

    def __post_init__(self):
        self._check_disabled()

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        self._check_disabled()
        return transition

    def _check_disabled(self) -> None:
        if self.enabled:
            raise NotImplementedError(
                f"{type(self).__name__} supports 'enabled: false' only; "
                "the action conversion is not implemented in FlagOS-Robo."
            )

    def get_config(self) -> dict[str, Any]:
        return {"enabled": self.enabled}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features
