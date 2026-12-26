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
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.optim import Optimizer

# Importing this module is what executes the @ProcessorStepRegistry.register
# decorators for the groot_n17_* steps named in the task yaml; the registry is
# populated by import side effect, so this line is load-bearing, not cosmetic.
import flagos_robo.models.vla.gr00t_n1_7.processor_gr00t_n1_7  # noqa: F401  register GR00T N1.7 processor steps
from flagos_robo.logger import logger
from flagos_robo.models.configs.types import FeatureType
from flagos_robo.models.utils.constants import ACTION, OBS_PREFIX
from flagos_robo.models.vla.base_policy import TrainablePolicy
from flagos_robo.models.vla.pretrained_config import PreTrainedConfig
from flagos_robo.platforms import get_platform
from flagos_robo.train.datasets.lerobot_dataset import (
    LeRobotDataset,
    LeRobotDatasetMetadata,
)
from flagos_robo.train.datasets.utils import dataset_to_policy_features
from flagos_robo.train.processor import PolicyProcessorPipeline
from flagos_robo.train.train_config import TrainConfig
from flagos_robo.train.utils.fsdp import build_fsdp_mesh, resolve_topology, shard_policy
from flagos_robo.train.utils.logging_utils import (
    AverageMeter,
    MetricsTracker,
    format_big_number,
)
from flagos_robo.train.utils.optim_setup import setup_optimizer_and_scheduler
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

# Monkey-patch: transformers 4.57+ kernel-hub discovery can't find flash_attn on some platforms
# (e.g. MUSA), but direct import works fine. Replace _lazy_imports so transformers uses flash_attn directly.
try:
    import transformers.modeling_flash_attention_utils as _fa_utils
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import pad_input, unpad_input

    _fa_utils._flash_fn = flash_attn_func
    _fa_utils._flash_varlen_fn = flash_attn_varlen_func
    _fa_utils._pad_fn = pad_input
    _fa_utils._unpad_fn = unpad_input

    def _patched_lazy_imports(implementation=None):
        return flash_attn_func, flash_attn_varlen_func, pad_input, unpad_input

    _fa_utils._lazy_imports = _patched_lazy_imports
except ImportError:
    pass


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    get_platform().manual_seed_all(seed)
    if get_platform().name() == "cuda":
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True  # Isaac tf32=True


def apply_fsdp2(policy, device_mesh, fsdp_config):
    """Apply FSDP2 sharding to Gr00tN17.

    Uses a MixedPrecisionPolicy that matches DeepSpeed bf16 behavior:
      bf16.enabled=true + ZeRO-2 → param_dtype=bf16, reduce_dtype=bf16, reshard=False
    """
    # Cast everything to fp32 first so the root param group has uniform dtype.
    policy = policy.float()

    return shard_policy(
        policy,
        mesh=device_mesh,
        config=fsdp_config,
        # assert_* rather than fsdp_units(): N1.7 assembles its unit list from
        # upstream Qwen3VL / DiT attribute paths behind hasattr guards, so an
        # upstream rename yields a SHORTER list, not an error, and FSDP would
        # silently shard less of the model. The assert turns that into a crash.
        blocks=policy.assert_fsdp_units_nonempty(),
        # Isaac-GR00T trains with fp32 params under bf16 autocast and fp32 grad
        # all-reduce; bf16 param_dtype gave grad relerr 2.8e-2 vs Isaac on the same batch.
        default_param_dtype=torch.float32,
        default_reduce_dtype=torch.float32,
        default_root_reshard=True,
    )


class _TailDropView(torch.utils.data.Dataset):
    """Restrict sampling to start frames whose full action horizon lies inside the episode.

    Matches Isaac-GR00T ShardedSingleStepDataset.get_effective_episode_length
    (len - action_horizon + 1, allow_padding=False): windows that would run past the
    episode end (padded tail chunks) are never sampled.
    """

    def __init__(self, ds, idx):
        self.__dict__["_ds"] = ds
        self.__dict__["_idx"] = list(idx)

    def __len__(self):
        return len(self._idx)

    def __getitem__(self, i):
        return self._ds[self._idx[i]]

    @property
    def num_frames(self):
        return len(self._idx)

    def __getattr__(self, n):
        return getattr(self.__dict__["_ds"], n)


def drop_episode_tails(dataset):
    """Wrap ``dataset`` so only indices with a full action horizon are sampled."""
    horizon = len(dataset.delta_indices["action"])
    idx = []
    for e in range(dataset.meta.total_episodes):
        ep = dataset.meta.episodes[e]
        a, b = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
        idx.extend(range(a, max(a, b - horizon + 1)))
    full = dataset.num_frames
    view = _TailDropView(dataset, idx)
    logger.info(f"drop-tail: action_horizon={horizon} kept {len(idx)}/{full} frames")
    return view


def make_dataset(config: TrainConfig, policy_config: PreTrainedConfig):
    # TODO: (yupu) Remove hard-coded video backend
    # After not much testing, It feels like that `torchcodec` is more robust than `pyav`
    # `pyav` crashes sometimes
    # torchcodec depends on NVIDIA NVDEC which is not available on all platforms (e.g. MUSA);
    # fall back to pyav for non-CUDA platforms.
    video_backend = "torchcodec" if get_platform().name() == "cuda" else "pyav"

    # Leave the revision to None
    ds_meta = LeRobotDatasetMetadata(root=config.data.data_path, revision=None)
    delta_timestamps = _resolve_delta_timestamps(policy_config, ds_meta)

    dataset = LeRobotDataset(
        root=config.data.data_path,
        episodes=None,
        delta_timestamps=delta_timestamps,
        revision=None,
        video_backend=video_backend,
        tolerance_s=config.data.tolerance_s,
    )

    return dataset


def _resolve_delta_timestamps(
    cfg: PreTrainedConfig, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the PreTrainedConfig.

    Args:
        cfg: The policy config (PreTrainedConfig) to read delta_indices from.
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
        if key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        if key.startswith(OBS_PREFIX) and cfg.observation_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.observation_delta_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


# datasets/utils.py
def format_train_tracker_step(train_tracker: MetricsTracker) -> str:
    def _format_meter_val(meter: AverageMeter) -> str:
        fmt = meter.fmt[1:] if meter.fmt.startswith(":") else meter.fmt
        return f"{meter.name}:{format(meter.val, fmt)}"

    display_list = [
        f"step:{format_big_number(train_tracker.steps)}",
        f"smpl:{format_big_number(train_tracker.samples)}",
        f"ep:{format_big_number(train_tracker.episodes)}",
        f"epch:{train_tracker.epochs:.2f}",
        *[_format_meter_val(m) for m in train_tracker.metrics.values()],
    ]
    return " ".join(display_list)


def make_policy(
    config: PreTrainedConfig,
    ds_meta: LeRobotDatasetMetadata | None = None,
):
    features = dataset_to_policy_features(ds_meta.features)

    # Use == instead of `is` for FeatureType.ACTION comparison
    # because flagos_robo.FeatureType and lerobot.FeatureType are different enum classes
    output_features = {key: ft for key, ft in features.items() if ft.type == FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}

    config.output_features = output_features
    config.input_features = input_features

    policy = TrainablePolicy.from_config(config)
    policy.to(get_platform().name())
    policy.train()

    return policy


def make_preprocessor_from_config(
    config: dict[str, Any] | list[str | dict[str, Any]],
    overrides: dict[str, Any] | None = None,
) -> PolicyProcessorPipeline[dict[str, Any], dict[str, Any]]:
    """
    Create a preprocessor pipeline from step configurations with optional overrides.

    This function creates a PolicyProcessorPipeline directly from step configurations,
    without requiring a pretrained path. It supports overriding step configurations
    similar to PolicyProcessorPipeline.from_pretrained().

    Args:
        config: Can be either:
            - A dict with "name" and "steps" fields (JSON format):
              {"name": "policy_preprocessor", "steps": [...]}
            - A list of step configurations (concise format):
              ["step_name", {"step_name": {...}}]
        overrides: Optional dictionary to override step configurations. Keys should
            match the step's registry_name. Example:
            {"device_processor": {"device": "cuda"},
             "normalizer_processor": {"stats": dataset.meta.stats}}

    Returns:
        A PolicyProcessorPipeline instance with the configured steps.

    Example (JSON format with overrides):
        ```python
        config = {
            "name": "policy_preprocessor",
            "steps": [
                {"registry_name": "device_processor", "config": {"device": "cpu"}},
                {"registry_name": "normalizer_processor", "config": {"eps": 1e-8}},
            ],
        }
        overrides = {
            "device_processor": {"device": "cuda"},
            "normalizer_processor": {"stats": dataset.meta.stats, "features": {...}},
        }
        preprocessor = make_preprocessor_from_config(config, overrides=overrides)
        # device_processor will use device="cuda" (overridden)
        # normalizer_processor will use eps=1e-8 (from config) and stats from overrides
        ```

    Example (concise list format):
        ```python
        steps = [
            "rename_observations_processor",
            "device_processor",
            {"normalizer_processor": {"eps": 1e-8}},
        ]
        preprocessor = make_preprocessor_from_config(steps)
        ```

    Raises:
        ValueError: If a step configuration is invalid or step cannot be instantiated.
        KeyError: If a registry name is not found.
    """
    from flagos_robo.train.processor.pipeline import ProcessorStepRegistry

    overrides = overrides or {}

    # Determine format and extract step configs
    if isinstance(config, (dict, DictConfig)) and "steps" in config:
        # JSON format: {"name": "...", "steps": [...]}
        if isinstance(config, DictConfig):
            config = OmegaConf.to_container(config, resolve=True)
        step_configs = config["steps"]
        pipeline_name = config.get("name", "policy_preprocessor")
    elif isinstance(config, list):
        # Concise list format
        step_configs = config
        pipeline_name = "policy_preprocessor"
    else:
        raise ValueError(f"Config must be a dict with 'steps' key or a list, got {type(config)}")

    steps = []
    for step_entry in step_configs:
        # Determine step format and normalize to standard dict
        if isinstance(step_entry, str):
            # Concise format: "step_name"
            step_dict = {"registry_name": step_entry, "config": {}}
        elif isinstance(step_entry, (dict, DictConfig)):
            if "registry_name" in step_entry:
                # JSON format: {"registry_name": "...", "config": {...}}
                if isinstance(step_entry, DictConfig):
                    step_entry = OmegaConf.to_container(step_entry, resolve=True)
                step_dict = step_entry
            elif len(step_entry) == 1:
                # Concise format: {"step_name": {...}}
                step_name = next(iter(step_entry.keys()))
                step_config = step_entry[step_name]
                if isinstance(step_config, DictConfig):
                    step_config = OmegaConf.to_container(step_config, resolve=True)
                step_dict = {"registry_name": step_name, "config": step_config}
            else:
                raise ValueError(
                    f"Step config dict must have either 'registry_name' or exactly one key, "
                    f"got {list(step_entry.keys())}"
                )
        else:
            raise ValueError(
                f"Step config must be str or dict, got {type(step_entry)}: {step_entry}"
            )

        # Get step class
        registry_name = step_dict["registry_name"]
        step_class = ProcessorStepRegistry.get(registry_name)

        # Merge config with overrides (overrides take precedence)
        try:
            base_config = step_dict.get("config", {})
            step_overrides = overrides.get(registry_name, {})
            merged_config = {**base_config, **step_overrides}

            step_instance = step_class(**merged_config)
            steps.append(step_instance)
        except Exception as e:
            raise ValueError(
                f"Failed to instantiate processor step '{registry_name}' "
                f"with config {merged_config}. Error: {e!s}"
            ) from e

    return PolicyProcessorPipeline(
        steps=steps,
        name=pipeline_name,
    )


def update_policy(
    train_metrics: MetricsTracker,
    policy,
    batch: Any,
    optimizer: Optimizer,
    use_amp: bool,
    grad_clip_norm: float,
    lr_scheduler=None,
    lock=None,
) -> MetricsTracker:
    """Run the GR00T optimizer step, clearing gradients before each forward."""
    return run_training_step(
        train_metrics,
        policy,
        batch,
        optimizer,
        loss_from_output=policy.training_loss,
        update_target=policy,
        use_amp=use_amp,
        grad_clip_norm=grad_clip_norm,
        lr_scheduler=lr_scheduler,
        lock=lock,
        zero_grad_before=True,
    )


def main(config: TrainConfig, seed: int):
    set_seed(seed)
    # D1-7: stricter switches than set_seed's, gated on FLAGOS_DETERMINISTIC.
    # Deliberately the first thing after set_seed and BEFORE set_device below:
    # CUBLAS_WORKSPACE_CONFIG is read when the cuBLAS handle is created, so
    # setting it later would leave use_deterministic_algorithms() to raise
    # inside some matmul instead of here. Note set_seed leaves
    # cudnn.deterministic=False; this flips it when alignment is requested.
    enable_determinism(seed)

    policy_config = PreTrainedConfig.from_train_config(config)

    local_rank = int(os.environ["LOCAL_RANK"])
    get_platform().set_device(local_rank)
    dist.init_process_group(
        backend=get_platform().dist_backend(), device_id=torch.device("cuda", local_rank)
    )
    device = get_platform().device(local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    is_main_process = rank == 0

    # Resolved once per run, not per step. None => instrumentation inert.
    precision_dump_dir = dump_dir_from_env()
    if precision_dump_dir is not None and is_main_process:
        logger.info(f"Precision dump enabled -> {precision_dump_dir}")

    step_log_dir = step_log_dir_from_env()
    if step_log_dir is not None and is_main_process:
        logger.info(f"Per-step log enabled -> {step_log_dir}")

    dataset = drop_episode_tails(make_dataset(config, policy_config))
    dist.barrier()

    policy = make_policy(config=policy_config, ds_meta=dataset.meta)
    dist.barrier()

    # Create processors - only provide dataset_stats if not resuming from saved processors
    preprocessor_overrides = {
        "device_processor": {"device": device.type},
        # No "normalizer_processor" entry, unlike train_gr00t_n1_5.py: N1.7 has no
        # standalone normalizer step.  Normalization happens inside
        # groot_n17_pack_inputs, which is where the stats below are injected.
        # make_preprocessor_from_config iterates the *steps* and looks each one up
        # with overrides.get(registry_name, {}) (see the loop above), so an override
        # key matching no step would be silently dropped rather than raising --
        # leaving the N1.5 key here would read as live wiring and be dead.
        #
        # N1.7 step names, matching examples/gr00t_n1_7/conf/train/gr00t_n1_7.yaml.
        # The dataset stats must be injected here rather than written into the
        # yaml: they are computed from the LeRobot metadata at runtime.
        "groot_n17_pack_inputs": {
            "stats": dataset.meta.stats,
            "normalize_min_max": True,
        },
        # Training-time random crop (upstream Gr00tN1d7Processor.train() ->
        # train_image_transform). Not serialized, so the saved preprocessor
        # loads with the eval center crop for serving.
        "groot_n17_vlm_encode": {"training": True},
    }

    dataloader, sampler = build_training_dataloader(dataset, config.system, seed)

    # Setup preprocessor
    preprocessor = None
    if config.data.preprocessor is not None:
        preprocessor = make_preprocessor_from_config(
            config.data.preprocessor, overrides=preprocessor_overrides
        )

    # Setup postprocessor (unnormalization for inference)
    postprocessor = None
    postprocessor_config = getattr(config.data, "postprocessor", None)
    if postprocessor_config is not None:
        postprocessor_overrides = {
            # No "unnormalizer_processor" entry -- see the preprocessor_overrides
            # comment above.  N1.7 un-normalizes inside
            # groot_n17_action_unpack_unnormalize.
            "groot_n17_action_unpack_unnormalize": {
                "stats": dataset.meta.stats,
                "normalize_min_max": True,
            },
        }
        postprocessor = make_preprocessor_from_config(
            postprocessor_config, overrides=postprocessor_overrides
        )

    num_frames = dataset.num_frames
    num_episodes = dataset.num_episodes

    # --- Activation checkpointing (wired, intentionally disabled) ---
    # GR00T N1.7 at the current model size fits in H800 HBM without recomputation,
    # so activation checkpointing is left OFF. The call below is the complete,
    # correct wiring; un-comment it to trade ~30% step time for activation memory.
    #
    # Placement rule: it MUST run BEFORE apply_fsdp2(). apply_activation_checkpointing
    # REPLACES target submodules in place (ptd_checkpoint_wrapper), and fully_shard
    # installs hooks on the modules it sees, so swapping modules afterwards would
    # leave the FSDP2 hooks attached to orphaned objects.
    #
    # units=... must reuse the SAME module list apply_fsdp2 shards (above it passes
    # blocks=policy.assert_fsdp_units_nonempty() to shard_policy), which is the
    # torchtitan convention: one checkpoint boundary per FSDP unit. Unlike pi,
    # GR00T's fsdp_units() is live code, so no checkpoint_patterns override is needed.
    # Use the assert_* variant here too, for the same silent-undershard reason.
    #
    # To enable, set in the task yaml:
    #     system.activation_checkpoint.mode: full        # or "selective"
    # ("selective" additionally reads selective_ac_option: "2" = every 2nd unit,
    #  or "op" = per-op SAC. "memory_budget" additionally requires torch.compile.)
    #
    # from flagos_robo.train.utils.activation_checkpoint import (
    #     apply_activation_checkpointing,
    # )
    #
    # apply_activation_checkpointing(
    #     policy,
    #     config.system.activation_checkpoint,
    #     units=policy.fsdp_units(),
    #     model_compile_enabled=False,
    # )

    # --- Apply FSDP2 ---
    fsdp_topology = resolve_topology(config.system.fsdp, world_size)
    device_mesh = build_fsdp_mesh(get_platform().name(), fsdp_topology)
    apply_fsdp2(policy, device_mesh, config.system.fsdp)

    # Setup optimizer and scheduler (applies freeze config internally)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(policy, config)

    dl_iter = cycle_dataloader(dataloader)

    effective_batch_size = config.system.batch_size * world_size
    # Resume needs the epoch boundary to replay older checkpoints faithfully.
    samples_per_epoch = num_frames // effective_batch_size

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

    policy.train()

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }

    train_tracker = MetricsTracker(
        effective_batch_size,
        num_frames,
        num_episodes,
        train_metrics,
        initial_step=step,
    )

    # `epoch` is 0 for a fresh run, or whatever the replay above left the
    # sampler on for a resumed one.
    sampler.set_epoch(epoch)

    for _ in range(step, config.system.train_steps):
        start_time = time.perf_counter()
        batch = next(dl_iter)
        if isinstance(batch, dict):  # lerobot: move batched tensors to device
            batch = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

        if preprocessor is not None:
            batch = preprocessor(batch)
        train_tracker.dataloading_s = time.perf_counter() - start_time

        train_tracker = update_policy(
            train_tracker,
            policy,
            batch,
            optimizer,
            use_amp=config.system.use_amp,
            grad_clip_norm=config.system.grad_clip_norm,
            lr_scheduler=lr_scheduler,
        )

        step += 1
        train_tracker.step()

        # Precision-alignment dump (off unless FLAGOS_PRECISION_DUMP is set).
        # Placed here deliberately: after `step += 1` so the recorded step
        # matches the number the log line prints, and BEFORE the log block
        # below, whose reset_averages() zeroes every meter's .val -- dumping
        # after it would record loss=0.0 on exactly the log_freq steps.
        # `.val` not the attribute itself: MetricsTracker.__getattr__ returns
        # the AverageMeter, and to_dict() would hand back the window average.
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
        # this hook point with the dump above for the same reset_averages()
        # reason, and reads the same `.val` meters, so the two artifacts of one
        # run cannot disagree. Written as a bare file append rather than via
        # `logger` because the line must start at column 0 with `[step N]`;
        # the logger prefixes a timestamp, which would break a `^\[step N\]`
        # grep over the resulting file.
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
        if samples_per_epoch > 0 and step % samples_per_epoch == 0:
            epoch += 1
            sampler.set_epoch(epoch)

        if step % config.system.log_freq == 0:
            rank = dist.get_rank() if dist.is_initialized() else 0
            logger.info(f"[Rank {rank}] step: {step} {format_train_tracker_step(train_tracker)}")
            train_tracker.reset_averages()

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

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train GR00T N1.7 model. This script is typically called by the FlagOS-Robo runner, not directly."
    )
    parser.add_argument(
        "--config-file", type=str, required=True, help="Path to the configuration YAML file"
    )
    args = parser.parse_args()

    config_file_path = args.config_file

    # Load config from YAML file (Hydra-generated config.yaml contains both train and experiment)
    config = OmegaConf.load(config_file_path)

    logger.info(f"full config: {config}")

    # Extract train config and convert to Pydantic TrainConfig (preserves raw configs)
    train_config = TrainConfig.from_hydra_config(config)

    # Extract experiment config (seed, exp_dir, etc.)
    experiment_config = OmegaConf.to_container(config.experiment, resolve=True)
    seed = experiment_config.get("seed", 42)

    logger.info("=" * 100)
    logger.info(f"Experiment: {experiment_config}")
    logger.info(f"Train config: {train_config}")

    main(train_config, seed)
