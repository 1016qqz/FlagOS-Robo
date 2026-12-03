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

"""FlagOS-Robo training config for the GR00T N1.7 policy.

This is the FlagOS side of the split that GR00T N1.5 already uses:

* ``configuration_gr00t_n1d7.Gr00tN1d7Config`` (ported verbatim from upstream)
  holds ARCHITECTURE constants -- layer counts, hidden sizes, action horizon.
* ``Gr00tN17Config`` below holds the FlagOS-Robo TRAINING surface -- which
  checkpoint to start from, which sub-modules to unfreeze, feature specs,
  normalization -- and is what ``flagos_robo.train`` serializes into
  ``config.json``.

Default values that mirror an upstream architecture constant carry the
upstream line number so a future upstream bump can be diffed field by field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from flagos_robo.models.configs.types import FeatureType, NormalizationMode, PolicyFeature
from flagos_robo.models.utils.constants import ACTION, OBS_STATE
from flagos_robo.models.vla.pretrained_config import PreTrainedConfig

if TYPE_CHECKING:
    from flagos_robo.train.train_config import TrainConfig


@dataclass
class Gr00tN17Config(PreTrainedConfig):
    """Configuration for the GR00T N1.7 policy."""

    # Path to the base GR00T N1.7 checkpoint (local dir or HuggingFace hub ID).
    # NOTE: nvidia/GR00T-N1.7 and its nvidia/Cosmos-Reason2-2B backbone are
    # GATED on HuggingFace; set `hf_access_token` (or HF_TOKEN in the env) once
    # access is granted.
    base_model_path: str = "nvidia/GR00T-N1.7"

    # Whether to initialize weights from base_model_path.  Fine-tuned
    # checkpoints set this to False and load weights from model.safetensors.
    load_pretrained: bool = True

    # HuggingFace token for the gated backbone.  Forwarded to upstream
    # Gr00tN1d7(transformers_loading_kwargs=...) as the "token" key, which is
    # the entry point upstream already provides (setup.py:64-65).
    hf_access_token: str | None = None
    hf_local_files_only: bool = False
    hf_cache_dir: str | None = None
    hf_revision: str | None = None

    # Fine-tuning control flags.  Upstream defaults keep the Qwen3-VL backbone
    # frozen and train projector + DiT + VL LayerNorm
    # (configuration_gr00t_n1d7.py:45-46, 112-114).
    tune_llm: bool = False
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True
    tune_vlln: bool = True
    # Number of top LLM layers to unfreeze; 0 keeps the whole LLM frozen
    # (configuration_gr00t_n1d7.py:43).
    tune_top_llm_layers: int = 0

    # Compute dtype for torch.autocast.
    compute_dtype: str = "bfloat16"

    # Embodiment tag used by the GR00T model.
    embodiment_tag: str = "new_embodiment"

    # State/action padding width.  N1.7 widened both to 132
    # (configuration_gr00t_n1d7.py:73-74); N1.5 used 64/32, so a N1.5
    # checkpoint cannot be resumed into this policy.
    max_state_dim: int = 132
    max_action_dim: int = 132

    # Future action steps predicted per forward pass
    # (configuration_gr00t_n1d7.py:75 action_horizon=40).
    chunk_size: int = 40

    # LoRA parameters (lora_rank=0 disables LoRA).
    lora_rank: int = 0
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_full_model: bool = False

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    def validate_features(self) -> None:
        if not self.input_features:
            raise ValueError("input_features must be set before calling validate_features")

        image_features = [k for k, v in self.input_features.items() if v.type == FeatureType.VISUAL]
        if not image_features:
            raise ValueError("Gr00tN17 requires at least one VISUAL feature in input_features.")

        if OBS_STATE not in self.input_features:
            self.input_features[OBS_STATE] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),
            )
        else:
            state_dim = self.input_features[OBS_STATE].shape[0]
            if state_dim > self.max_state_dim:
                raise ValueError(
                    f"State dimension {state_dim} exceeds max_state_dim {self.max_state_dim}."
                )

        if not self.output_features:
            raise ValueError("output_features must be set before calling validate_features")
        action_dim = self.output_features[ACTION].shape[0]
        if action_dim > self.max_action_dim:
            raise ValueError(
                f"Action dimension {action_dim} exceeds max_action_dim {self.max_action_dim}."
            )

    def transformers_loading_kwargs(self) -> dict[str, Any]:
        """Loading kwargs for the gated Cosmos-Reason2-2B backbone.

        Keys are only present when set, because upstream passes this dict
        straight into ``from_pretrained``.
        """
        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "local_files_only": self.hf_local_files_only,
        }
        if self.hf_revision is not None:
            kwargs["revision"] = self.hf_revision
        if self.hf_cache_dir is not None:
            kwargs["cache_dir"] = self.hf_cache_dir
        if self.hf_access_token is not None:
            kwargs["token"] = self.hf_access_token
        return kwargs

    @classmethod
    def from_train_config(cls, train_config: TrainConfig) -> Gr00tN17Config:
        model_cfg = train_config.model
        kwargs: dict[str, Any] = dict(
            base_model_path=model_cfg.checkpoint_dir,
            tune_llm=model_cfg.get("tune_llm", False),
            tune_visual=model_cfg.get("tune_visual", False),
            tune_projector=model_cfg.get("tune_projector", True),
            tune_diffusion_model=model_cfg.get("tune_diffusion_model", True),
            tune_vlln=model_cfg.get("tune_vlln", True),
            tune_top_llm_layers=model_cfg.get("tune_top_llm_layers", 0),
            compute_dtype=model_cfg.get("compute_dtype", "bfloat16"),
            embodiment_tag=model_cfg.get("embodiment_tag", "new_embodiment"),
            max_state_dim=model_cfg.get("max_state_dim", 132),
            max_action_dim=model_cfg.get("max_action_dim", 132),
            chunk_size=model_cfg.get("chunk_size", 40),
            hf_access_token=model_cfg.get("hf_access_token", None),
            hf_local_files_only=model_cfg.get("hf_local_files_only", False),
            hf_cache_dir=model_cfg.get("hf_cache_dir", None),
            hf_revision=model_cfg.get("hf_revision", None),
            lora_rank=model_cfg.get("lora_rank", 0),
            lora_alpha=model_cfg.get("lora_alpha", 16),
            lora_dropout=model_cfg.get("lora_dropout", 0.1),
            lora_full_model=model_cfg.get("lora_full_model", False),
        )
        raw_norm = model_cfg.get("normalization_mapping", None)
        if raw_norm is not None:
            kwargs["normalization_mapping"] = {k: NormalizationMode(v) for k, v in raw_norm.items()}
        return cls(**kwargs)

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> Gr00tN17Config:
        if "normalization_mapping" in data and isinstance(data["normalization_mapping"], dict):
            data["normalization_mapping"] = {
                k: NormalizationMode(v) for k, v in data["normalization_mapping"].items()
            }
        return cls(**data)
