# GR00T N1.7 ProcessorStep implementations for the FlagOS-Robo training pipeline.
#
# Structurally adapted from the N1.5 counterpart
# (flagos_robo/models/vla/gr00t_n1_5/processor_gr00t.py), but the VLM input
# chain is NOT a copy: N1.5 encodes with Eagle2 and emits ``eagle_*`` tensors,
# while N1.7 encodes with Qwen3-VL and emits
# input_ids / attention_mask / pixel_values / image_grid_thw.
#
# Every divergence from N1.5 below is annotated with the upstream line that
# forced it, so the next sync can re-check them mechanically.
#
# SPDX-License-Identifier: Apache-2.0

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from einops import rearrange
from PIL import Image

from flagos_robo.models.utils.constants import (
    ACTION,
    OBS_IMAGE,
    OBS_IMAGES,
    OBS_STATE,
)
from flagos_robo.models.vla.gr00t_n1_7.processing_gr00t_n1d7 import (
    EMBODIMENT_TAG_TO_PROJECTOR_INDEX,
    build_processor,
)
from flagos_robo.train.processor.core import EnvTransition, TransitionKey
from flagos_robo.train.processor.pipeline import ProcessorStep, ProcessorStepRegistry

# Keys that the Qwen3-VL processor must produce itself. The upstream collator
# refuses to accept them as pre-existing features
# (processing_gr00t_n1d7.py:128-134) and the backbone consumes exactly these
# four (modules/qwen3_backbone.py:146-147).
VLM_OUTPUT_KEYS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")


def _flatten_numeric_stats(stats: dict[str, Any] | None) -> dict[str, torch.Tensor]:
    """Flatten nested normalization stats to ``{"key.stat": tensor}`` for safetensors.

    Non-numeric entries are skipped: dataset ``meta/stats.json`` may carry
    bookkeeping such as ``__fingerprints__`` (sha256 strings per feature), which
    ``torch.as_tensor`` cannot convert and which normalization never reads.
    """
    if not stats:
        return {}
    flat: dict[str, torch.Tensor] = {}
    for key, sub in stats.items():
        if not isinstance(sub, dict):
            continue
        for stat_name, value in sub.items():
            if isinstance(value, torch.Tensor):
                flat[f"{key}.{stat_name}"] = value.detach().cpu()
                continue
            arr = np.asarray(value)
            if arr.dtype.kind not in "biufc":
                continue
            flat[f"{key}.{stat_name}"] = torch.as_tensor(arr).cpu()
    return flat


def _to_uint8_np_bhwc(img: torch.Tensor | np.ndarray) -> np.ndarray:
    """Normalize an image batch to (B, H, W, C) uint8."""
    if isinstance(img, np.ndarray):
        if img.ndim == 3:  # (H, W, C) single image from inference
            img = img[np.newaxis]
        if img.ndim == 4 and img.shape[-1] in (1, 3):  # already (B, H, W, C)
            return img.astype(np.uint8)
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(img, 0, 1) * 255.0
        return rearrange(img.astype(np.uint8), "b c h w -> b h w c")
    if img.dtype.is_floating_point:
        img = (img.clamp(0, 1) * 255.0).to(torch.uint8)
    return rearrange(img.cpu().numpy(), "b c h w -> b h w c")


@dataclass
@ProcessorStepRegistry.register(name="groot_n17_pack_inputs")
class GrootN17PackInputsStep(ProcessorStep):
    """Pack video/state/action/language/embodiment, min-max normalizing before padding.

    Differences from the N1.5 step (``groot_pack_inputs``):

    * No ``state_mask`` is emitted. The N1.7 action head reads only
      embodiment_id / state / action / action_mask (gr00t_n1d7.py:201,220,267);
      ``state_mask`` appears nowhere in the N1.7 package, so emitting it would
      be dead weight that silently diverges from upstream.
    * ``embodiment_mapping`` defaults to the N1.7 projector-index table
      (processing_gr00t_n1d7.py:61-77). The N1.5 table is incompatible: it uses
      short tag names and maps ``new_embodiment`` to 31 instead of 10.
    * ``state_horizon`` is load-bearing here: gr00t_n1d7.py:204 asserts
      ``state.shape[1] == state_history_length``.
    """

    state_horizon: int = 1
    action_horizon: int = 40
    max_state_dim: int = 132
    max_action_dim: int = 132
    language_key: str = "task"
    formalize_language: bool = True
    embodiment_tag: str = "new_embodiment"
    embodiment_mapping: dict[str, int] = field(
        default_factory=lambda: dict(EMBODIMENT_TAG_TO_PROJECTOR_INDEX)
    )
    normalize_min_max: bool = True
    # Isaac-GR00T alignment: map [q01, q99] -> [-1, 1] (fallback to min/max
    # when q01/q99 are absent) and clip normalized values to [-1, 1].
    use_percentiles: bool = True
    clip_outliers: bool = True
    stats: dict[str, dict[str, Any]] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        obs = transition.get(TransitionKey.OBSERVATION, {}) or {}
        comp = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {}

        def _align_vec(vec: Any, target_dim: int, *, default: float) -> torch.Tensor:
            t = torch.as_tensor(vec)
            t = t.flatten().to(
                dtype=torch.float32,
                device=next(
                    (v.device for v in obs.values() if isinstance(v, torch.Tensor)),
                    torch.device("cpu"),
                ),
            )
            d = int(t.shape[-1]) if t.numel() > 0 else 0
            if d == target_dim:
                return t
            if d < target_dim:
                pad = torch.full((target_dim - d,), default, dtype=t.dtype, device=t.device)
                return torch.cat([t, pad], dim=0)
            return t[:target_dim]

        def _min_max_norm(x: torch.Tensor, key: str) -> torch.Tensor:
            if not self.normalize_min_max:
                return x
            if self.stats is None or key not in self.stats:
                return x
            stats_k = self.stats[key]
            last_dim = x.shape[-1]
            use_pct = self.use_percentiles and "q01" in stats_k and "q99" in stats_k
            lo_key, hi_key = ("q01", "q99") if use_pct else ("min", "max")
            min_v = _align_vec(stats_k.get(lo_key, torch.zeros(last_dim)), last_dim, default=0.0)
            max_v = _align_vec(stats_k.get(hi_key, torch.ones(last_dim)), last_dim, default=1.0)
            denom = max_v - min_v
            mask = denom != 0
            safe_denom = torch.where(mask, denom, torch.ones_like(denom))
            mapped = 2 * (x - min_v) / safe_denom - 1
            out = torch.where(mask, mapped, torch.zeros_like(mapped))
            if self.clip_outliers:
                out = out.clamp(-1.0, 1.0)
            return out

        # 1) Video -> (B, T, V, C, H, W) uint8
        img_keys = sorted(
            [k for k in obs if k.startswith(OBS_IMAGES) and not k.endswith("_is_pad")]
        )
        if not img_keys and OBS_IMAGE in obs:
            img_keys = [OBS_IMAGE]
        if img_keys:
            cams = [_to_uint8_np_bhwc(obs[k]) for k in img_keys]
            video = np.stack(cams, axis=1)  # (B, V, H, W, C)
            video = np.expand_dims(video, axis=1)  # (B, 1, V, H, W, C)
            video = np.transpose(video, (0, 1, 2, 5, 3, 4))  # (B, 1, V, C, H, W)
            obs["video"] = video
            for k in img_keys:
                obs.pop(k, None)

        # 2) Language (plain string). Unlike N1.5 (processor_gr00t.py:396) the
        # N1.7 processor does NOT wrap it as str([lang]) -- upstream passes the
        # bare string into the chat template (processing_gr00t_n1d7.py:470-476).
        # Kept per sample: a collated batch carries one instruction per row
        # (upstream processes each sample's own content.text,
        # processing_gr00t_n1d7.py:705-718). A bare str is left as a str and
        # broadcast by groot_n17_vlm_encode.
        lang = comp.get(self.language_key)
        if isinstance(lang, (list, tuple)):
            comp["language"] = [self._norm_lang(x) for x in lang]
        else:
            comp["language"] = self._norm_lang(lang)

        # 3) State -> (B, state_horizon, max_state_dim). No state_mask: see the
        # class docstring (N1.7 action head never reads one).
        if OBS_STATE in obs:
            state = obs[OBS_STATE]
            if isinstance(state, np.ndarray):
                state = torch.as_tensor(state, dtype=torch.float32)
            if state.dim() == 1:
                state = state.unsqueeze(0)  # (D,) -> (1, D)
            if state.dim() != 2:
                raise ValueError(f"state must be (B, D), got {tuple(state.shape)}")
            bsz, d = state.shape
            if self.normalize_min_max:
                state = _min_max_norm(state, OBS_STATE)
            state = state.unsqueeze(1)  # (B, 1, D)
            if self.state_horizon > 1:
                state = state.repeat(1, self.state_horizon, 1)
            if d > self.max_state_dim:
                state = state[:, :, : self.max_state_dim]
                d = self.max_state_dim
            elif d < self.max_state_dim:
                pad = torch.zeros(
                    bsz,
                    state.shape[1],
                    self.max_state_dim - d,
                    dtype=state.dtype,
                    device=state.device,
                )
                state = torch.cat([state, pad], dim=2)
            obs["state"] = state

        # 4) Action/action_mask -> (B, action_horizon, max_action_dim).
        # Both are consumed by the N1.7 action head
        # (gr00t_n1d7.py:205-208 state/action, :220 action_mask).
        action = transition.get(TransitionKey.ACTION)
        if isinstance(action, torch.Tensor):
            if self.normalize_min_max:
                if action.dim() == 2:
                    action = _min_max_norm(action, ACTION)
                elif action.dim() == 3:
                    b, t, d = action.shape
                    flat = action.reshape(b * t, d)
                    flat = _min_max_norm(flat, ACTION)
                    action = flat.view(b, t, d)
            if action.dim() == 2:
                action = action.unsqueeze(1).repeat(1, self.action_horizon, 1)
            elif action.dim() == 3:
                b, t, d = action.shape
                if t < self.action_horizon:
                    last = action[:, -1:, :]
                    pad = last.repeat(1, self.action_horizon - t, 1)
                    action = torch.cat([action, pad], dim=1)
                elif t > self.action_horizon:
                    action = action[:, : self.action_horizon, :]
            else:
                raise ValueError(f"action must be (B, D) or (B, T, D), got {tuple(action.shape)}")

            b, t, d = action.shape
            if d > self.max_action_dim:
                action = action[:, :, : self.max_action_dim]
                d = self.max_action_dim
            elif d < self.max_action_dim:
                pad = torch.zeros(
                    b, t, self.max_action_dim - d, dtype=action.dtype, device=action.device
                )
                action = torch.cat([action, pad], dim=2)
            action_mask = torch.zeros(
                b, t, self.max_action_dim, dtype=torch.bool, device=action.device
            )
            action_mask[:, :, :d] = True
            transition[TransitionKey.ACTION] = action
            comp["action_mask"] = action_mask

        # 5) Embodiment id -> LongTensor (B,), selects the per-embodiment
        # projector inside the action head (gr00t_n1d7.py:201).
        emb_id = self.embodiment_mapping.get(self.embodiment_tag)
        if emb_id is None:
            raise KeyError(
                f"embodiment_tag '{self.embodiment_tag}' is not in embodiment_mapping "
                f"(known: {sorted(self.embodiment_mapping)}). N1.7 tag names differ from "
                "N1.5 -- see processing_gr00t_n1d7.py:61-77."
            )
        bsz = None
        device = torch.device("cpu")
        for v in [*obs.values(), transition.get(TransitionKey.ACTION)]:
            if isinstance(v, torch.Tensor):
                bsz = v.shape[0]
                device = v.device
                break
        if bsz is None and "video" in obs and isinstance(obs["video"], np.ndarray):
            bsz = obs["video"].shape[0]
        if bsz is None:
            bsz = 1
        comp["embodiment_id"] = torch.full((bsz,), emb_id, dtype=torch.long, device=device)

        transition[TransitionKey.OBSERVATION] = obs
        transition[TransitionKey.COMPLEMENTARY_DATA] = comp
        return transition

    def transform_features(self, features):
        return features

    def _norm_lang(self, lang: Any) -> str:
        if not lang:
            lang = "Perform the task."
        lang = str(lang)
        if self.formalize_language:
            # Same as upstream processing_gr00t_n1d7.py:713-716.
            lang = re.sub(r"[^\w\s]", "", lang.lower())
        return lang

    def get_config(self) -> dict[str, Any]:
        """Serializable config. ``stats`` is excluded (saved via state_dict)."""
        return {
            "state_horizon": self.state_horizon,
            "action_horizon": self.action_horizon,
            "max_state_dim": self.max_state_dim,
            "max_action_dim": self.max_action_dim,
            "language_key": self.language_key,
            "formalize_language": self.formalize_language,
            "embodiment_tag": self.embodiment_tag,
            "embodiment_mapping": self.embodiment_mapping,
            "normalize_min_max": self.normalize_min_max,
            "use_percentiles": self.use_percentiles,
            "clip_outliers": self.clip_outliers,
        }

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Flatten normalization stats so they can be saved to safetensors."""
        return _flatten_numeric_stats(self.stats)

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Rebuild nested stats from the flat safetensors layout."""
        if not state:
            return
        reconstructed: dict[str, dict[str, Any]] = {}
        for flat_key, tensor in state.items():
            if "." in flat_key:
                key, stat_name = flat_key.rsplit(".", 1)
                reconstructed.setdefault(key, {})[stat_name] = tensor
        if reconstructed:
            self.stats = reconstructed


@dataclass
@ProcessorStepRegistry.register(name="groot_n17_vlm_encode")
class GrootN17VlmEncodeStep(ProcessorStep):
    """Build ``vlm_content`` {text, images} for the Qwen3-VL processor.

    Replaces N1.5's ``groot_eagle_encode``. Mirrors upstream
    ``Gr00tN1d7Processor._apply_vlm_processing``
    (processing_gr00t_n1d7.py:455-488), including its two divergences from
    N1.5:

    * ``add_generation_prompt=False`` (upstream line 478); N1.5 used ``True``
      (processor_gr00t.py:401).
    * the bare language string is passed, not ``str([lang])``
      (N1.5: processor_gr00t.py:396).

    ``process_vision_info`` is NOT called: Qwen3VLProcessor takes PIL images
    directly (processing_gr00t_n1d7.py:120-125).
    """

    model_name: str = ""
    transformers_loading_kwargs: dict[str, Any] = field(default_factory=dict)
    # Image transform, matching upstream Gr00tN1d7Processor with
    # use_albumentations=True (processing_gr00t_n1d7.py:306-318) and the
    # released processor_config.json values. ``training`` selects the random
    # crop (train) vs the center crop (eval/serve). It is NOT serialized by
    # get_config, so a saved pipeline loads in eval mode; training scripts
    # turn it on via preprocessor overrides.
    use_albumentations: bool = True
    shortest_image_edge: int = 256
    crop_fraction: float = 0.95
    random_rotation_angle: int | None = 0
    color_jitter_params: dict[str, float] | None = field(
        default_factory=lambda: {"brightness": 0.0, "contrast": 0.0, "saturation": 0.0, "hue": 0.0}
    )
    training: bool = False
    _proc: Any | None = field(default=None, init=False, repr=False)
    _transforms: Any | None = field(default=None, init=False, repr=False)

    def _image_transform(self) -> Any:
        if self._transforms is None:
            from flagos_robo.models.vla.gr00t_n1_7.image_augmentations import (
                build_image_transformations_albumentations,
            )

            self._transforms = build_image_transformations_albumentations(
                None,
                None,
                self.random_rotation_angle,
                self.color_jitter_params,
                self.shortest_image_edge,
                self.crop_fraction,
            )
        train_tf, eval_tf = self._transforms
        return train_tf if self.training else eval_tf

    @property
    def proc(self) -> Any:
        if self._proc is None:
            if not self.model_name:
                raise ValueError(
                    "groot_n17_vlm_encode requires 'model_name' (a local Qwen3-VL/GR00T-N1.7 "
                    "checkpoint dir or HF repo id) to load the chat template."
                )
            self._proc = build_processor(self.model_name, self.transformers_loading_kwargs)
            self._proc.tokenizer.padding_side = "left"
        return self._proc

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        obs = transition.get(TransitionKey.OBSERVATION, {}) or {}
        comp = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {}

        if "video" not in obs:
            return transition

        video = obs["video"]  # (B, T, V, C, H, W) uint8
        bsz = video.shape[0]
        lang = comp.get("language", "Perform the task.")
        if isinstance(lang, (list, tuple)):
            if len(lang) != bsz:
                raise ValueError(f"language has {len(lang)} entries for batch size {bsz}")
            langs = [x or "Perform the task." for x in lang]
        else:
            langs = [lang or "Perform the task."] * bsz
        contents: list[dict[str, Any]] = []
        for b in range(bsz):
            vt = video[b]
            if vt.ndim != 5:
                flat = rearrange(vt, "t v h w c -> (t v) h w c")
                n_img = vt.shape[0] * vt.shape[1]
            else:
                t, v = vt.shape[0], vt.shape[1]
                flat = rearrange(vt, "t v c h w -> (t v) h w c")
                n_img = t * v
            images = [Image.fromarray(np.asarray(flat[i], dtype=np.uint8)) for i in range(n_img)]
            if self.use_albumentations:
                # One replay shared across all views and frames of this
                # sample, as upstream _get_vlm_inputs (processing_gr00t_n1d7.py:745-757).
                from flagos_robo.models.vla.gr00t_n1_7.image_augmentations import (
                    apply_with_replay,
                )

                out, _ = apply_with_replay(self._image_transform(), images)
                images = [
                    Image.fromarray(t.permute(1, 2, 0).cpu().numpy().astype(np.uint8))
                    for t in out
                ]
            conversation = [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": img} for img in images],
                        {"type": "text", "text": langs[b]},
                    ],
                }
            ]
            text = self.proc.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )
            contents.append({"text": text, "images": images, "conversation": conversation})

        comp["vlm_content"] = contents
        transition[TransitionKey.OBSERVATION] = obs
        transition[TransitionKey.COMPLEMENTARY_DATA] = comp
        return transition

    def transform_features(self, features):
        return features

    def get_config(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "transformers_loading_kwargs": self.transformers_loading_kwargs,
            "use_albumentations": self.use_albumentations,
            "shortest_image_edge": self.shortest_image_edge,
            "crop_fraction": self.crop_fraction,
            "random_rotation_angle": self.random_rotation_angle,
            "color_jitter_params": self.color_jitter_params,
        }


@dataclass
@ProcessorStepRegistry.register(name="groot_n17_vlm_collate")
class GrootN17VlmCollateStep(ProcessorStep):
    """Collate ``vlm_content`` into input_ids/attention_mask/pixel_values/image_grid_thw.

    Replaces N1.5's ``groot_eagle_collate``. Mirrors upstream
    ``Gr00tN1d7DataCollator.__call__`` (processing_gr00t_n1d7.py:103-138):
    texts are gathered into a list and images are FLATTENED into one list
    (upstream line 118) -- Qwen3-VL tracks per-image grids via
    ``image_grid_thw``, so no nesting is used.

    Unlike N1.5 the emitted keys carry no ``eagle_`` prefix: the backbone
    reads exactly ``input_ids / attention_mask / pixel_values /
    image_grid_thw`` (modules/qwen3_backbone.py:146-147).
    """

    model_name: str = ""
    transformers_loading_kwargs: dict[str, Any] = field(default_factory=dict)
    _proc: Any | None = field(default=None, init=False, repr=False)

    @property
    def proc(self) -> Any:
        if self._proc is None:
            if not self.model_name:
                raise ValueError(
                    "groot_n17_vlm_collate requires 'model_name' (a local Qwen3-VL/GR00T-N1.7 "
                    "checkpoint dir or HF repo id) to build the Qwen3VLProcessor."
                )
            self._proc = build_processor(self.model_name, self.transformers_loading_kwargs)
            # Left padding, for Flash-Attention compatibility
            # (processing_gr00t_n1d7.py:98-99).
            self._proc.tokenizer.padding_side = "left"
        return self._proc

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        obs = transition.get(TransitionKey.OBSERVATION, {}) or {}
        comp = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {}
        contents = comp.get("vlm_content")
        if not contents:
            return transition

        text_list: list[str] = []
        image_inputs: list[Any] = []
        for content in contents:
            text_list.append(content["text"])
            image_inputs += list(content["images"])

        vlm_inputs = self.proc(
            text=text_list,
            images=image_inputs,
            return_tensors="pt",
            padding=True,
        )
        for k, v in vlm_inputs.items():
            comp[k] = v

        # Free the intermediates: the raw video is now fully encoded.
        comp.pop("vlm_content", None)
        obs.pop("video", None)
        transition[TransitionKey.OBSERVATION] = obs
        transition[TransitionKey.COMPLEMENTARY_DATA] = comp
        return transition

    def transform_features(self, features):
        return features

    def get_config(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "transformers_loading_kwargs": self.transformers_loading_kwargs,
        }


@dataclass
@ProcessorStepRegistry.register(name="groot_n17_action_unpack_unnormalize")
class GrootN17ActionUnpackUnnormalizeStep(ProcessorStep):
    """Slice model actions to the env dim and invert the pack-step normalization.

    Exact inverse of ``GrootN17PackInputsStep``'s min-max mapping:
    forward ``y = 2*(x-min)/denom - 1`` (y=0 where denom==0),
    inverse ``x = (y+1)/2*denom + min`` (x=min where denom==0).
    """

    env_action_dim: int = 0
    normalize_min_max: bool = True
    # Isaac-GR00T alignment: map [q01, q99] -> [-1, 1] (fallback to min/max
    # when q01/q99 are absent) and clip normalized values to [-1, 1].
    use_percentiles: bool = True
    clip_outliers: bool = True
    stats: dict[str, dict[str, Any]] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        action = transition.get(TransitionKey.ACTION)
        if not isinstance(action, torch.Tensor):
            return transition

        # Keep all timesteps (action chunking); trim only the feature dim.
        if self.env_action_dim and action.shape[-1] >= self.env_action_dim:
            action = action[..., : self.env_action_dim]

        if self.normalize_min_max and self.stats is not None:
            stats_k = self.stats.get(ACTION, {})
            d = action.shape[-1]
            use_pct = self.use_percentiles and "q01" in stats_k and "q99" in stats_k
            lo_key, hi_key = ("q01", "q99") if use_pct else ("min", "max")
            if self.clip_outliers:
                action = action.clamp(-1.0, 1.0)
            min_v = torch.as_tensor(
                stats_k.get(lo_key, torch.zeros(d)), dtype=action.dtype, device=action.device
            )
            max_v = torch.as_tensor(
                stats_k.get(hi_key, torch.ones(d)), dtype=action.dtype, device=action.device
            )
            if min_v.numel() != d:
                min_v = torch.nn.functional.pad(min_v.flatten()[:d], (0, max(0, d - min_v.numel())))
                min_v = min_v.to(action.device, dtype=action.dtype)
            if max_v.numel() != d:
                max_v = torch.nn.functional.pad(max_v.flatten()[:d], (0, max(0, d - max_v.numel())))
                max_v = max_v.to(action.device, dtype=action.dtype)
            denom = max_v - min_v
            mask = denom != 0
            safe_denom = torch.where(mask, denom, torch.ones_like(denom))
            inv = (action + 1.0) * 0.5 * safe_denom + min_v
            action = torch.where(mask, inv, min_v)

        transition[TransitionKey.ACTION] = action
        return transition

    def transform_features(self, features):
        return features

    def get_config(self) -> dict[str, Any]:
        return {
            "env_action_dim": self.env_action_dim,
            "normalize_min_max": self.normalize_min_max,
            "use_percentiles": self.use_percentiles,
            "clip_outliers": self.clip_outliers,
        }

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Flatten normalization stats so they can be saved to safetensors."""
        return _flatten_numeric_stats(self.stats)

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Rebuild nested stats from the flat safetensors layout."""
        if not state:
            return
        reconstructed: dict[str, dict[str, Any]] = {}
        for flat_key, tensor in state.items():
            if "." in flat_key:
                key, stat_name = flat_key.rsplit(".", 1)
                reconstructed.setdefault(key, {})[stat_name] = tensor
        if reconstructed:
            self.stats = reconstructed
