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

"""GR00T N1.7 policy wrapper for FlagOS-Robo training.

File layout in this package
---------------------------
* ``gr00t_n1d7.py`` + ``configuration_gr00t_n1d7.py`` -- verbatim ports of
  the upstream NVIDIA/Isaac-GR00T files (module paths rewritten only).
  ``gr00t_n1d7.py`` contains ``Gr00tN1d7`` (the actual network, a
  ``PreTrainedModel``) and the ``AutoConfig``/``AutoModel`` registrations that
  make ``from_pretrained("GR00T-N1.7-3B")`` work.  Do not merge these into
  this file; keeping them separate makes it easy to diff against upstream when
  NVIDIA releases a new version.
* ``configuration_gr00t_n1_7.py`` -- FlagOS-Robo training surface config
  (``Gr00tN17Config``): checkpoint path, fine-tuning flags, dtype, etc.
* ``modeling_gr00t_n1_7.py`` (this file) -- FlagOS-Robo ``TrainablePolicy``
  wrapper (``Gr00tN17``): FSDP sharding, parameter freezing, checkpoint I/O.

Same shape as ``modeling_gr00t_n1_5.Gr00tN15``: a thin ``TrainablePolicy``
around the ported upstream ``Gr00tN1d7`` module.  Three differences from N1.5
are forced by upstream code, not by preference:

1. VLM input keys are ``input_ids / attention_mask / pixel_values /
   image_grid_thw`` (qwen3_backbone.py:146-147), not N1.5's ``eagle_*``.
   The raw ``vlm_content`` key is also forwarded because upstream
   ``Gr00tN1d7.prepare_input`` collates it on the fly (gr00t_n1d7.py:549-559).
2. ``set_trainable_parameters`` on the action head takes a third argument,
   ``tune_vlln`` (gr00t_n1d7.py:112-114).
3. The N1.7 backbone has NO ``fsdp_units()`` -- upstream removed the Eagle
   backbone that provided it -- so the shardable units are assembled here
   from the Qwen3-VL submodules and the DiT blocks.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor, nn

from flagos_robo.models.utils.constants import SAFETENSORS_FILE, resolve_pretrained_dir
from flagos_robo.models.vla.base_policy import TrainablePolicy
from flagos_robo.models.vla.gr00t_n1_7.configuration_gr00t_n1_7 import Gr00tN17Config
from flagos_robo.models.vla.gr00t_n1_7.configuration_gr00t_n1d7 import Gr00tN1d7Config
from flagos_robo.models.vla.gr00t_n1_7.gr00t_n1d7 import Gr00tN1d7

GR00T_CONFIG_DIR = "gr00t_config"

# Keys the upstream model consumes, split by what they are.
# VLM tensors produced by Gr00tN1d7DataCollator (qwen3_backbone.py:146-147).
_VLM_KEYS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
# Action-head tensors shared by train and inference.
#
# N1.7 dropped state_mask. N1.5 carried it (modeling_gr00t_n1_5.py:145,177) and
# its processor built it (processor_gr00t.py:230-233), but in N1.7 the string
# "state_mask" appears nowhere in the upstream model package: the action head
# reads exactly action_input.{embodiment_id,state,action,action_mask}
# (gr00t_n1d7.py:201,204-208,220,267,302,305,462) and the upstream collator
# stacks only state/action/action_mask/embodiment_id
# (processing_gr00t_n1d7.py:136-137, :596-605). Listing it here would be a
# silent no-op that invites a processor to emit a tensor the model ignores.
#
# state must arrive as [B, state_history_length, max_state_dim] -- gr00t_n1d7.py:204
# asserts shape[1] == config.state_history_length before flattening to [B, 1, -1].
_ACTION_HEAD_KEYS = ("state", "embodiment_id")
# Train-only supervision tensors; must NOT be passed at inference time.
_SUPERVISION_KEYS = ("action", "action_mask")


class Gr00tN17(TrainablePolicy[dict[str, Tensor]]):
    """Wrapper around the GR00T N1.7 model for FlagOS-Robo training."""

    @staticmethod
    def training_loss(output: dict[str, Tensor]) -> Tensor:
        return output["loss"]

    def __init__(self, config: Gr00tN17Config):
        super().__init__(config)
        config.validate_features()

        loading_kwargs = config.transformers_loading_kwargs()

        if config.load_pretrained:
            self._groot_model = Gr00tN1d7.from_pretrained(
                config.base_model_path,
                transformers_loading_kwargs=loading_kwargs,
            )
        else:
            gr00t_config = Gr00tN1d7Config.from_pretrained(config.base_model_path)
            self._groot_model = Gr00tN1d7(
                gr00t_config,
                transformers_loading_kwargs=loading_kwargs,
            )

        # Apply the fine-tuning flags in both branches: from_pretrained restores
        # whatever requires_grad the checkpoint's own config implied, which is
        # not necessarily what this training run asked for.
        self._groot_model.backbone.set_trainable_parameters(
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            tune_top_llm_layers=config.tune_top_llm_layers,
        )
        self._groot_model.action_head.set_trainable_parameters(
            tune_projector=config.tune_projector,
            tune_diffusion_model=config.tune_diffusion_model,
            tune_vlln=config.tune_vlln,
        )

        if config.input_features:
            self.input_features = config.input_features
        if config.output_features:
            self.output_features = config.output_features

    # -------------------------
    # Checkpoint I/O
    # -------------------------
    def _save_pretrained(self, save_directory: Path, state_dict=None) -> None:
        """Save a self-contained GR00T N1.7 checkpoint."""
        save_directory = Path(save_directory)

        gr00t_config_dir = save_directory / GR00T_CONFIG_DIR
        gr00t_config_dir.mkdir(parents=True, exist_ok=True)
        self._groot_model.config.save_pretrained(gr00t_config_dir)

        save_config = dataclasses.replace(
            self.config,
            base_model_path=GR00T_CONFIG_DIR,
            load_pretrained=False,
        )
        save_config._save_pretrained(save_directory)

        if state_dict is None:
            state_dict = self.state_dict()
        state_dict = {k: v.clone().contiguous() for k, v in state_dict.items()}
        save_file(state_dict, str(save_directory / SAFETENSORS_FILE))

    @classmethod
    def from_pretrained(cls, pretrained_path, device="cpu", *, config=None):
        """Load a fine-tuned N1.7 checkpoint without re-downloading the base model."""
        path = resolve_pretrained_dir(Path(pretrained_path), SAFETENSORS_FILE)
        if config is None:
            config = Gr00tN17Config.from_pretrained(path)

        base_model_path = Path(config.base_model_path)
        if not base_model_path.is_absolute():
            base_model_path = path / base_model_path

        config = dataclasses.replace(
            config,
            base_model_path=str(base_model_path),
            load_pretrained=False,
        )

        return super().from_pretrained(pretrained_path, device=device, config=config)

    # -------------------------
    # Forward / inference
    # -------------------------
    @staticmethod
    def _filter_batch(batch: dict[str, Tensor], *, training: bool) -> dict[str, Any]:
        """Keep only the keys upstream Gr00tN1d7 consumes.

        An allowlist, not a denylist: a dataset key that upstream does not know
        about would otherwise reach ``prepare_input`` and be moved to device as
        if it were a model input.
        """
        allowed = set(_VLM_KEYS) | set(_ACTION_HEAD_KEYS)
        if training:
            allowed |= set(_SUPERVISION_KEYS)

        out: dict[str, Any] = {k: v for k, v in batch.items() if k in allowed}
        # vlm_content is a nested python structure, not a tensor; upstream
        # collates it inside prepare_input (gr00t_n1d7.py:549-559).
        if "vlm_content" in batch:
            out["vlm_content"] = batch["vlm_content"]
        return out

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Training forward pass; delegates to upstream Gr00tN1d7.forward."""
        groot_inputs = self._filter_batch(batch, training=True)

        device = next(self.parameters()).device
        use_bf16 = self.config.compute_dtype == "bfloat16"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = self._groot_model.forward(groot_inputs)

        return {"loss": outputs["loss"]}

    @torch.no_grad()
    def predict_action(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Predict actions by delegating to upstream Gr00tN1d7.get_action.

        Returns ``{"action": tensor}`` of shape (B, action_horizon, action_dim).
        """
        self.eval()
        groot_inputs = self._filter_batch(batch, training=False)

        device = next(self.parameters()).device
        use_bf16 = self.config.compute_dtype == "bfloat16"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = self._groot_model.get_action(groot_inputs)

        return {"action": outputs["action_pred"]}

    # -------------------------
    # FSDP
    # -------------------------
    def fsdp_units(self) -> list[nn.Module]:
        """Shardable units for FSDP.

        Built here rather than delegated: unlike the N1.5 Eagle backbone,
        upstream's Qwen3Backbone does not define ``fsdp_units()``.  Each
        ``getattr`` guard tracks one upstream attribute path -- if a future
        upstream bump renames one, this returns FEWER units and silently
        degrades sharding, so ``assert_fsdp_units_nonempty`` below is the
        tripwire, and ``train_gr00t_n1_7.py`` calls THAT, not this.

        All three paths are verified against real source, not inferred:

        * ``backbone.model`` is a ``Qwen3VLForConditionalGeneration``
          (modules/qwen3_backbone.py:85).
        * ``.visual`` -- qwen3_backbone.py:112 does
          ``self.model.visual.requires_grad_(False)`` and :137 ``.eval()``.
          Its block list is ``.blocks``: transformers
          ``Qwen3VLVisionModel.__init__`` sets
          ``self.blocks = nn.ModuleList([Qwen3VLVisionBlock(...)])``
          (models/qwen3_vl/modeling_qwen3_vl.py:642, iterated at :698).
        * ``.language_model.layers`` -- qwen3_backbone.py:92-93 pops from
          exactly this path to honour ``select_layer``; the owner is
          ``Qwen3VLTextModel``, whose ``self.layers = nn.ModuleList(...)``
          is modeling_qwen3_vl.py:737. This is NOT the N1.5/Eagle
          ``.language_model.model.layers`` shape (gr00t_n1.py:247).
        * ``action_head.model.transformer_blocks`` -- gr00t_n1d7.py:55/62
          assign ``self.model = AlternateVLDiT(...)`` / ``DiT(...)``, and
          both set ``self.transformer_blocks`` (modules/dit.py:286, :449).

        Not sharded, deliberately: ``action_head.vl_self_attention``
        (a ``SelfAttentionTransformer``, which also owns a
        ``transformer_blocks`` list at dit.py:449). N1.5 excludes it the
        same way -- its action-head ``fsdp_units()`` returns only
        ``list(self.model.transformer_blocks)`` (gr00t_n1.py:497-498).

        The secondary names in each loop (``layers`` for the vision tower,
        ``dit``/``net`` for the head) are now known-dead against the pinned
        upstream; they are kept as rename insurance, with the assert as the
        detector if every candidate misses.
        """
        units: list[nn.Module] = []

        backbone = self._groot_model.backbone
        vlm = getattr(backbone, "model", None)

        # Vision tower blocks (Qwen3VL: model.visual.blocks).
        visual = getattr(vlm, "visual", None)
        for attr in ("blocks", "layers"):
            blocks = getattr(visual, attr, None)
            if blocks is not None:
                units.extend(list(blocks))
                break

        # LLM decoder layers (Qwen3VL: model.language_model.layers --
        # NOT .model.layers, which is the N1.5/Eagle shape).
        language_model = getattr(vlm, "language_model", None)
        llm_layers = getattr(language_model, "layers", None)
        if llm_layers is None:
            inner = getattr(language_model, "model", None)
            llm_layers = getattr(inner, "layers", None)
        if llm_layers is not None:
            units.extend(list(llm_layers))

        # DiT transformer blocks in the action head (dit.py:286).
        action_head = self._groot_model.action_head
        for owner_name in ("model", "dit", "net"):
            owner = getattr(action_head, owner_name, None)
            blocks = getattr(owner, "transformer_blocks", None)
            if blocks is not None:
                units.extend(list(blocks))
                break

        return units

    def assert_fsdp_units_nonempty(self) -> list[nn.Module]:
        """Fail loudly when attribute drift empties the FSDP unit list."""
        units = self.fsdp_units()
        if not units:
            raise RuntimeError(
                "Gr00tN17.fsdp_units() returned no units. Upstream attribute "
                "paths likely changed (expected backbone.model.visual.blocks, "
                "backbone.model.language_model.layers, "
                "action_head.model.transformer_blocks)."
            )
        return units
