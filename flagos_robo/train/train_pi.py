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

# Mainly adopted from
# https://github.com/huggingface/lerobot/blob/2b304eeb841ae6c371e3dd341bbbb9dd254b07cb/src/lerobot/scripts/lerobot_train.py

import argparse
import os
import random
import time
from typing import Any, TypedDict

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.optim import Optimizer
from typing_extensions import Unpack

from flagos_robo.logger import logger
from flagos_robo.models.configs.types import FeatureType, PolicyFeature
from flagos_robo.models.pi0.configuration_pi0 import PI0Config
from flagos_robo.models.pi0.modeling_pi0 import PI0Policy
from flagos_robo.models.pi05.configuration_pi05 import PI05Config
from flagos_robo.models.pi05.modeling_pi05 import PI05Policy
from flagos_robo.models.utils.constants import (
    ACTION,
    OBS_PREFIX,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
    REWARD,
)
from flagos_robo.platforms import get_platform
from flagos_robo.train.datasets.lerobot_dataset import (
    LeRobotDataset,
    LeRobotDatasetMetadata,
)
from flagos_robo.train.datasets.transforms import ImageTransforms
from flagos_robo.train.datasets.utils import dataset_to_policy_features
from flagos_robo.train.processor import PolicyAction, PolicyProcessorPipeline
from flagos_robo.train.processor.converters import (
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from flagos_robo.train.train_config import DataConfig, FSDPConfig, TrainConfig
from flagos_robo.train.utils.fsdp import build_fsdp_mesh, resolve_topology, shard_policy
from flagos_robo.train.utils.logging_utils import AverageMeter, MetricsTracker
from flagos_robo.train.utils.optim_setup import CosineDecayWithWarmupSchedulerConfig
from flagos_robo.train.utils.training_runtime import (
    build_training_dataloader,
    resume_training,
    save_training_checkpoint,
)
from flagos_robo.train.utils.training_step import cycle_dataloader, run_training_step
from flagos_robo.utils.determinism import (
    enable_determinism,
)
from flagos_robo.utils.precision_dump import (
    append_step_log,
    dump_dir_from_env,
    dump_step,
    step_log_dir_from_env,
)

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}


def set_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    get_platform().manual_seed_all(seed)
    if get_platform().name() == "cuda":
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = False


def init_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    get_platform().set_device(local_rank)
    torch.distributed.init_process_group(
        backend=get_platform().dist_backend(), init_method="env://"
    )

    return local_rank


def apply_fsdp(policy, fsdp_config: FSDPConfig | None = None):
    """Shard the policy for data-parallel training.

    Uses torch.distributed.fsdp.fully_shard (FSDP2): per-parameter DTensor
    sharding, applied in place on the root module only.

    Only the root module is sharded. The pi0/pi0.5 decoder forward reaches into
    submodule weights directly (modeling_pi0.py builds its own attention loop),
    so wrapping submodules as separate FSDP units would expose un-all-gathered
    DTensors to those manual accesses. A single root unit all-gathers every
    parameter in one pre-forward hook, which keeps those accesses valid.

    reshard_after_forward=False matches FSDP1's SHARD_GRAD_OP (ZeRO-2): keep
    parameters unsharded between forward and backward, shard only gradients and
    optimizer state.
    """
    fsdp_config = fsdp_config or FSDPConfig()
    topology = resolve_topology(fsdp_config, dist.get_world_size())

    mesh = build_fsdp_mesh(get_platform().name(), topology)
    return shard_policy(
        policy,
        mesh=mesh,
        config=fsdp_config,
        blocks=[],  # PI reaches into decoder weights directly; root-only is required.
        default_param_dtype=torch.bfloat16,
        # fp32 keeps the FSDP1 gradient-reduction semantics above byte-for-byte,
        # so the FSDP2 port changes nothing numerically by default.
        # Cost of that default: with blocks=[] there is ONE root unit, so torch's
        # foreach_reduce allocates the reduce-scatter staging buffer for the whole
        # UNSHARDED gradient set -- sum(padded_unsharded_numel) * itemsize, which
        # does NOT shrink as you add ranks. At peak the bf16 gradients and the
        # fp32 staging buffer are resident together.
        # Set `system.fsdp.reduce_dtype: bfloat16` in the task yaml to halve that
        # buffer (itemsize 4 -> 2). It only changes the wire/accumulation dtype of
        # the reduce-scatter; foreach_reduce casts back before writing .grad, so
        # the fp32 master copy in the optimizer is untouched.
        # If memory is the real bottleneck, the bigger lever is
        # `system.fsdp.root_reshard_after_forward: true` (ZeRO-2 -> ZeRO-3):
        # default_root_reshard=False keeps all parameters unsharded between
        # forward and backward, which costs far more than the staging buffer.
        default_reduce_dtype=torch.float32,
        default_root_reshard=False,
    )


# TODO: (yupu) Re-enable wandb
# def init_wandb(config, *, resuming: bool, log_code: bool = False, enabled: bool = True):
#     if not enabled:
#         wandb.init(mode="disabled")
#         return

#     ckpt_dir = pathlib.Path(config.checkpoint_dir)
#     if not ckpt_dir.exists():
#         raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
#     if resuming:
#         run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
#         wandb.init(id=run_id, resume="must", project=config.project_name)
#     else:
#         wandb.init(
#             name=config.exp_name, config=vars(config), project=config.project_name
#         )
#         (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

#     if log_code:
#         wandb.run.log_code(epath.Path(__file__).parent.parent)


def make_dataset(cfg: DataConfig, policy_config):
    # TODO: (yupu) Support image transforms
    enable_image_transform = False
    video_backend = get_platform().default_video_backend()
    image_transforms = ImageTransforms(cfg.image_transforms) if enable_image_transform else None
    # Leave the revision to None
    ds_meta = LeRobotDatasetMetadata(root=cfg.data_path, revision=None)
    delta_timestamps = resolve_delta_timestamps(policy_config, ds_meta)

    dataset = LeRobotDataset(
        root=cfg.data_path,
        episodes=None,
        delta_timestamps=delta_timestamps,
        image_transforms=image_transforms,
        revision=None,
        video_backend=video_backend,
        tolerance_s=cfg.tolerance_s,
    )

    if cfg.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return dataset


def resolve_delta_timestamps(cfg, ds_meta: LeRobotDatasetMetadata) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the PreTrainedConfig.

    Args:
        cfg: The policy config (PI0Config or PI05Config) to read delta_indices from.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    delta_timestamps = {}
    for key in ds_meta.features:
        if key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        if key.startswith(OBS_PREFIX) and cfg.observation_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.observation_delta_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


def raise_feature_mismatch_error(
    provided_features: set[str],
    expected_features: set[str],
) -> None:
    """
    Raises a standardized ValueError for feature mismatches between dataset/environment and policy config.
    """
    missing = expected_features - provided_features
    extra = provided_features - expected_features
    # TODO (jadechoghari): provide a dynamic rename map suggestion to the user.
    raise ValueError(
        f"Feature mismatch between dataset/environment and policy config.\n"
        f"- Missing features: {sorted(missing) if missing else 'None'}\n"
        f"- Extra features: {sorted(extra) if extra else 'None'}\n\n"
        f"Please ensure your dataset and policy use consistent feature names.\n"
        f"If your dataset uses different observation keys (e.g., cameras named differently), "
        f"use the `--rename_map` argument, for example:\n"
        f'  --rename_map=\'{{"observation.images.left": "observation.images.camera1", '
        f'"observation.images.top": "observation.images.camera2"}}\''
    )


def validate_visual_features_consistency(
    cfg: PI0Config,
    features: dict[str, PolicyFeature],
) -> None:
    """
    Validates visual feature consistency between a policy config and provided dataset/environment features.

    Args:
        cfg (PreTrainedConfig): The model or policy configuration containing input_features and type.
        features (Dict[str, PolicyFeature]): A mapping of feature names to PolicyFeature objects.
    """
    expected_visuals = {k for k, v in cfg.input_features.items() if v.type == FeatureType.VISUAL}
    provided_visuals = {k for k, v in features.items() if v.type == FeatureType.VISUAL}
    if not provided_visuals.issubset(expected_visuals):
        raise_feature_mismatch_error(provided_visuals, expected_visuals)


def make_policy(
    cfg,
    ds_meta: LeRobotDatasetMetadata | None = None,
    rename_map: dict[str, str] | None = None,
    model_variant: str = "pi0",
):
    """
    Instantiate a policy model.

    This factory function handles the logic of creating a policy, which requires
    determining the input and output feature shapes. These shapes can be derived
    either from a `LeRobotDatasetMetadata` object or an `EnvConfig` object. The function
    can either initialize a new policy from scratch or load a pretrained one.

    Args:
        cfg: The configuration for the policy to be created (PI0Config or PI05Config).
             If `cfg.pretrained_path` is set, the policy will be loaded with weights from that path.
        ds_meta: Dataset metadata used to infer feature shapes and types. Also provides
                 statistics for normalization layers.
        rename_map: Optional mapping of dataset or environment feature keys to match
                 expected policy feature names (e.g., `"left"` → `"camera1"`).
        model_variant: Model variant to use, either "pi0" or "pi0.5".

    Returns:
        An instantiated and device-placed policy model (PI0Policy or PI05Policy).
    """

    # Select policy class based on model variant
    if model_variant == "pi0.5":
        policy_cls = PI05Policy
    else:
        policy_cls = PI0Policy

    kwargs = {}
    features = dataset_to_policy_features(ds_meta.features)

    cfg.output_features = {
        # Changed from ft.type is FeatureType.ACTION to ft.type == FeatureType.ACTION
        # for different enum classes: flagos_robo.FeatureType vs lerobot.FeatureType
        key: ft
        for key, ft in features.items()
        if ft.type == FeatureType.ACTION
    }
    if not cfg.input_features:
        cfg.input_features = {
            key: ft for key, ft in features.items() if key not in cfg.output_features
        }
    kwargs["config"] = cfg

    # PI0 finetuning, so always load a pretrained policy.
    # Load a pretrained policy and override the config if needed (for example, if there are inference-time
    # hyperparameters that we want to vary).
    kwargs["pretrained_name_or_path"] = cfg.pretrained_path
    policy = policy_cls.from_pretrained(cfg.pretrained_path, config=cfg)

    policy.to(device=cfg.device, dtype=torch.bfloat16)
    assert isinstance(policy, torch.nn.Module)

    # policy = torch.compile(policy, mode="reduce-overhead")

    if not rename_map:
        validate_visual_features_consistency(cfg, features)
    # TODO: (jadechoghari) - add a check_state(cfg, features) and check_action(cfg, features)

    return policy


class ProcessorConfigKwargs(TypedDict, total=False):
    """
    A TypedDict defining the keyword arguments for processor configuration.

    This provides type hints for the optional arguments passed to `make_pre_post_processors`,
    improving code clarity and enabling static analysis.

    Attributes:
        preprocessor_config_filename: The filename for the preprocessor configuration.
        postprocessor_config_filename: The filename for the postprocessor configuration.
        preprocessor_overrides: A dictionary of overrides for the preprocessor configuration.
        postprocessor_overrides: A dictionary of overrides for the postprocessor configuration.
        dataset_stats: Dataset statistics for normalization.
    """

    preprocessor_config_filename: str | None
    postprocessor_config_filename: str | None
    preprocessor_overrides: dict[str, Any] | None
    postprocessor_overrides: dict[str, Any] | None
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None


def make_pre_post_processors(
    pretrained_path: str | None = None,
    **kwargs: Unpack[ProcessorConfigKwargs],
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """
    Create or load pre- and post-processor pipelines for a given policy.

    This function acts as a factory. It can either load existing processor pipelines
    from a pretrained path or create new ones from scratch based on the policy
    configuration. Each policy type has a dedicated factory function for its
    processors (e.g., `make_tdmpc_pre_post_processors`).

    Args:
        policy_cfg: The configuration of the policy for which to create processors.
        pretrained_path: An optional path to load pretrained processor pipelines from.
            If provided, pipelines are loaded from this path.
        **kwargs: Keyword arguments for processor configuration, as defined in
            `ProcessorConfigKwargs`.

    Returns:
        A tuple containing the input (pre-processor) and output (post-processor) pipelines.

    Raises:
        NotImplementedError: If a processor factory is not implemented for the given
            policy configuration type.
    """
    return (
        PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=pretrained_path,
            config_filename=kwargs.get(
                "preprocessor_config_filename",
                f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
            ),
            overrides=kwargs.get("preprocessor_overrides", {}),
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        ),
        PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=pretrained_path,
            config_filename=kwargs.get(
                "postprocessor_config_filename",
                f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
            ),
            overrides=kwargs.get("postprocessor_overrides", {}),
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )


def update_policy(
    train_metrics: MetricsTracker,
    policy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    lr_scheduler=None,
    lock=None,
) -> MetricsTracker:
    """Run the PI optimizer step while retaining its FSDP1 unwrap and grad order."""
    policy_model = policy
    return run_training_step(
        train_metrics,
        policy,
        batch,
        optimizer,
        loss_from_output=policy_model.training_loss,
        update_target=policy_model,
        use_amp=getattr(policy_model.config, "use_amp", False),
        grad_clip_norm=grad_clip_norm,
        lr_scheduler=lr_scheduler,
        lock=lock,
        zero_grad_before=False,
        train_mode_each_step=True,
    )


def main(config: TrainConfig, seed: int):
    set_seed(seed)
    # Stricter switches than set_seed's, gated on FLAGOS_DETERMINISTIC. Must run
    # before any device is selected below: CUBLAS_WORKSPACE_CONFIG is read when
    # the cuBLAS handle is created, so setting it later would leave
    # use_deterministic_algorithms() to raise inside some matmul instead of
    # here. set_seed above leaves cudnn.deterministic=False; this flips it when
    # alignment is requested. Mirrors train_gr00t_n1_5.py so that "both entry
    # points configure determinism identically" is a property of the code
    # rather than a convention.
    enable_determinism(seed)

    model_name = config.model.model_name.lower()
    if model_name not in ["pi0", "pi0.5"]:
        raise ValueError(f"Invalid model_name: {model_name}. Must be 'pi0' or 'pi0.5'")

    # Load base config from checkpoint
    if model_name == "pi0.5":
        policy_config = PI05Config.from_pretrained(config.model.checkpoint_dir)
    else:
        policy_config = PI0Config.from_pretrained(config.model.checkpoint_dir)

    # Override with any model-specific fields from YAML
    model_config_overrides = config.model.get_model_config_dict()
    for key, value in model_config_overrides.items():
        if hasattr(policy_config, key):
            setattr(policy_config, key, value)
        else:
            logger.warning(f"Model config field '{key}' not found in {model_name} config, ignoring")

    # Set training-specific fields
    policy_config.pretrained_path = config.model.checkpoint_dir
    policy_config.use_amp = config.system.use_amp

    local_rank = init_distributed()
    device = get_platform().device(local_rank)

    rank = dist.get_rank()
    is_main_process = rank == 0 and local_rank == 0
    policy_config.device = str(device)

    if is_main_process:
        logger.info(f"Policy config ({model_name}): {policy_config}")

    # Resolved once per run, not per step. None => instrumentation inert.
    precision_dump_dir = dump_dir_from_env()
    if precision_dump_dir is not None and is_main_process:
        logger.info(f"Precision dump enabled -> {precision_dump_dir}")

    step_log_dir = step_log_dir_from_env()
    if step_log_dir is not None and is_main_process:
        logger.info(f"Per-step log enabled -> {step_log_dir}")

    dataset = make_dataset(config.data, policy_config)

    dist.barrier()

    rename_map = config.data.rename_map

    policy = make_policy(
        cfg=policy_config,
        ds_meta=dataset.meta,
        rename_map=rename_map,
        model_variant=model_name,
    )

    dist.barrier()

    # Create processors - only provide dataset_stats if not resuming from saved processors
    processor_kwargs = {}
    postprocessor_kwargs = {}
    # Only provide dataset_stats when not resuming from saved processor state
    processor_kwargs["dataset_stats"] = dataset.meta.stats

    if not config.data.use_quantiles and model_name == "pi0.5":
        from flagos_robo.models.configs.types import NormalizationMode

        policy.config.normalization_mapping = {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }

    processor_kwargs["preprocessor_overrides"] = {
        "device_processor": {"device": device.type},
        "normalizer_processor": {
            "stats": dataset.meta.stats,
            "features": {
                **policy.config.input_features,
                **policy.config.output_features,
            },
            "norm_map": policy.config.normalization_mapping,
        },
        "tokenizer_processor": {"tokenizer_name": config.model.tokenizer_path},
    }

    if rename_map is not None:
        processor_kwargs["preprocessor_overrides"]["rename_observations_processor"] = {
            "rename_map": rename_map
        }
    postprocessor_kwargs["postprocessor_overrides"] = {
        "unnormalizer_processor": {
            "stats": dataset.meta.stats,
            "features": policy.config.output_features,
            "norm_map": policy.config.normalization_mapping,
        },
    }

    if is_main_process:
        logger.info(f"processor_kwargs: {processor_kwargs}")
        logger.info(f"postprocessor_kwargs: {postprocessor_kwargs}")

    preprocessor, postprocessor = make_pre_post_processors(
        pretrained_path=policy_config.pretrained_path,
        **processor_kwargs,
        **postprocessor_kwargs,
    )

    # --- Activation checkpointing (wired, intentionally disabled) ---
    # pi0/pi0.5 at the current model size fits in H800 HBM without recomputation,
    # so activation checkpointing is left OFF. The call below is the complete,
    # correct wiring; un-comment it to trade ~30% step time for activation memory.
    #
    # Placement rule: it MUST run BEFORE apply_fsdp(). apply_activation_checkpointing
    # REPLACES target submodules in place (ptd_checkpoint_wrapper), and fully_shard
    # installs hooks on the modules it sees, so swapping modules afterwards would
    # leave the FSDP2 hooks attached to orphaned objects.
    #
    # units=[] is deliberate, and it means `checkpoint_patterns` is the only usable
    # selector for pi: with units=None/[] and no patterns, apply_activation_checkpointing
    # finds no targets and returns a no-op (activation_checkpoint.py:117-126). pi's
    # fsdp_units() is dead code (see modeling_pi0.py fsdp_units docstring) because
    # modeling_pi0.py hand-writes the decoder attention loop. So to actually enable
    # this, set in the task yaml:
    #     system.activation_checkpoint.mode: full          # or "selective"
    #     system.activation_checkpoint.checkpoint_patterns: ["model\\.paligemma.*layers\\.\\d+$"]
    # and verify the regex matches by printing the resolved target FQNs first.
    #
    # from flagos_robo.train.utils.activation_checkpoint import (
    #     apply_activation_checkpointing,
    # )
    #
    # apply_activation_checkpointing(
    #     policy,
    #     config.system.activation_checkpoint,
    #     units=[],
    #     model_compile_enabled=False,
    # )

    policy = apply_fsdp(policy, config.system.fsdp)

    # Convert optimizer_betas to tuple if it's a list
    optimizer_betas = config.model.optimizer.betas
    if isinstance(optimizer_betas, list):
        optimizer_betas = tuple(optimizer_betas)

    # TODO: (yupu) Should we let the user choose between config and policy preset?
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=config.model.optimizer.lr,
        betas=optimizer_betas,
        eps=config.model.optimizer.eps,
        weight_decay=config.model.optimizer.weight_decay,
    )
    scheduler_config = CosineDecayWithWarmupSchedulerConfig(
        num_warmup_steps=config.model.optimizer.scheduler.warmup_steps,
        num_decay_steps=config.model.optimizer.scheduler.decay_steps,
        peak_lr=config.model.optimizer.lr,
        decay_lr=config.model.optimizer.scheduler.decay_lr,
    )
    lr_scheduler = scheduler_config.build(optimizer, config.system.train_steps)

    dataloader, sampler = build_training_dataloader(dataset, config.system, seed)

    dist.barrier()

    dl_iter = cycle_dataloader(dataloader)

    policy.train()

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }

    effective_batch_size = config.system.batch_size * dist.get_world_size()

    # Resume needs the epoch boundary to replay older checkpoints faithfully.
    samples_per_epoch = len(dataset) // effective_batch_size

    step, epoch = resume_training(
        config.system.checkpoint.resume_from,
        policy,
        optimizer,
        lr_scheduler,
        dl_iter,
        sampler,
        samples_per_epoch,
    )

    dist.barrier()

    train_tracker = MetricsTracker(
        effective_batch_size,
        dataset.num_frames,
        dataset.num_episodes,
        train_metrics,
        initial_step=step,
    )

    # `epoch` is 0 for a fresh run, or whatever the replay above left the
    # sampler on for a resumed one.
    dataloader.sampler.set_epoch(epoch)

    for _ in range(step, config.system.train_steps):
        start_time = time.perf_counter()
        batch = next(dl_iter)
        batch = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        batch = preprocessor(batch)
        train_tracker.dataloading_s = time.perf_counter() - start_time

        train_tracker = update_policy(
            train_tracker,
            policy,
            batch,
            optimizer,
            config.system.grad_clip_norm,
            lr_scheduler=lr_scheduler,
        )

        step += 1
        train_tracker.step()

        # Precision-alignment dump (off unless FLAGOS_PRECISION_DUMP is set).
        # Replaces an unconditional `print(train_tracker)` that fired on every
        # step of every rank -- 3 ranks x 200 steps of untagged stdout, which
        # is both noise and useless for alignment because it carries no rank
        # and no stable field layout.
        # Placed here deliberately: after `step += 1` so the recorded step
        # matches the number the log line prints, and before the log block
        # below. `.val` not the attribute itself: MetricsTracker.__getattr__
        # returns the AverageMeter, and to_dict() would hand back the window
        # average instead of this step's value.
        if precision_dump_dir is not None:
            dump_step(
                precision_dump_dir,
                step,
                loss=float(train_tracker.loss.val),
                rank=rank,
                extra={
                    "grad_norm": float(train_tracker.grad_norm.val),
                    "lr": float(train_tracker.lr.val),
                },
            )

        # Per-step plain-text log (off unless FLAGOS_STEP_LOG is set). Shares
        # this hook point with the dump above and reads the same `.val` meters,
        # so the two artifacts of one run cannot disagree. Written as a bare
        # file append rather than via `logger` because the line must start at
        # column 0 with `[step N]`; the logger prefixes a timestamp, which
        # would break a `^\[step N\]` grep over the resulting file.
        if step_log_dir is not None:
            append_step_log(
                step_log_dir,
                step,
                loss=float(train_tracker.loss.val),
                rank=rank,
                extra={
                    "grad_norm": float(train_tracker.grad_norm.val),
                    "lr": float(train_tracker.lr.val),
                },
            )

        # Update epoch counter for sampler.set_epoch() when we've processed one epoch worth of samples
        # This ensures proper data shuffling across epochs in distributed training.
        # The `> 0` guard matters: samples_per_epoch is an integer division, so a
        # dataset smaller than one effective batch (len(dataset) < batch_size *
        # world_size) makes it 0 and the modulo would raise ZeroDivisionError on
        # the very first step. Mirrors train_gr00t_n1_5.py.
        if samples_per_epoch > 0 and step % samples_per_epoch == 0:
            epoch += 1
            dataloader.sampler.set_epoch(epoch)

        if step % config.system.log_freq == 0 and is_main_process:
            logger.info(f"step: {step} loss: {train_tracker}")

        if (
            config.system.checkpoint.save_checkpoint
            and step % config.system.checkpoint.save_freq == 0
        ):
            save_training_checkpoint(
                config=config,
                step=step,
                policy=policy,
                policy_to_save=policy,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                dataloader=dataloader,
                sampler=sampler,
                is_main_process=is_main_process,
            )

    if is_main_process:
        logger.info("Training completed")

    # Properly clean up the distributed process group
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train PI0/PI0.5 model. This script is typically called by the FlagOS-Robo runner, not directly."
    )
    parser.add_argument(
        "--config-file", type=str, required=True, help="Path to the configuration YAML file"
    )
    args = parser.parse_args()

    config_file_path = args.config_file

    # Load config from YAML file (Hydra-generated config.yaml contains both train and experiment)
    config = OmegaConf.load(config_file_path)

    # Extract train config and convert to Pydantic TrainConfig
    train_config = TrainConfig.from_hydra_config(config)

    # Extract experiment config (seed, exp_dir, etc.)
    experiment_config = OmegaConf.to_container(config.experiment, resolve=True)
    seed = experiment_config.get("seed", 42)

    logger.info("=" * 100)
    logger.info(f"Experiment: {experiment_config}")
    logger.info(f"Train config: {train_config}")

    # Run training with both configs
    main(train_config, seed)
