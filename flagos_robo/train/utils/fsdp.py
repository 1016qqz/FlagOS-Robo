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

"""Model-agnostic FSDP2 topology, precision, and sharding plan.

Inspired by Cosmos Framework's ParallelDims and ShardPlan. Models choose their
safe block boundary; this module owns the common FSDP2 lifecycle.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

from flagos_robo.logger import logger
from flagos_robo.train.train_config import FSDPConfig

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


@dataclass(frozen=True)
class FSDPTopology:
    shard_degree: int
    replicate_degree: int


def resolve_topology(config: FSDPConfig, world_size: int) -> FSDPTopology:
    """Resolve and validate the two data-parallel axes before collectives start."""
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    shard = config.shard_degree
    replicate = config.replicate_degree
    if shard != -1 and shard < 1:
        raise ValueError(f"fsdp.shard_degree must be -1 or positive, got {shard}")
    if replicate != -1 and replicate < 1:
        raise ValueError(f"fsdp.replicate_degree must be -1 or positive, got {replicate}")
    if shard == -1 and replicate == -1:
        shard, replicate = world_size, 1
    elif shard == -1:
        if world_size % replicate:
            raise ValueError(
                f"fsdp.replicate_degree={replicate} must divide world_size={world_size}"
            )
        shard = world_size // replicate
    elif replicate == -1:
        if world_size % shard:
            raise ValueError(f"fsdp.shard_degree={shard} must divide world_size={world_size}")
        replicate = world_size // shard
    if shard * replicate != world_size:
        raise ValueError(
            f"fsdp.shard_degree({shard}) * fsdp.replicate_degree({replicate}) "
            f"must equal world_size({world_size})"
        )
    if _is_rank_zero():
        # -1 means "infer from world_size"; print what it resolved TO, because a
        # wrong replicate_degree silently changes which ranks all-reduce.
        logger.info(
            f"[fsdp] topology world_size={world_size} "
            f"shard_degree={shard} (requested {config.shard_degree}) "
            f"replicate_degree={replicate} (requested {config.replicate_degree})"
        )
    return FSDPTopology(shard, replicate)


def _is_rank_zero() -> bool:
    """Rank-0 gate that also holds before/without process-group init."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return True


def build_fsdp_mesh(device_type: str, topology: FSDPTopology):
    """Use a 2-D HSDP mesh only when replication is active."""
    if topology.replicate_degree > 1:
        mesh = init_device_mesh(
            device_type,
            (topology.replicate_degree, topology.shard_degree),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
    else:
        mesh = init_device_mesh(device_type, (topology.shard_degree,))
    if _is_rank_zero():
        logger.info(
            f"[fsdp] mesh device_type={device_type} "
            f"mode={'HSDP-2D' if topology.replicate_degree > 1 else 'FSDP-1D'} "
            f"shape={tuple(mesh.shape)} dim_names={mesh.mesh_dim_names} "
            f"dp_replicate={topology.replicate_degree} dp_shard={topology.shard_degree}"
        )
    return mesh


def shard_policy(
    policy: nn.Module,
    *,
    mesh,
    config: FSDPConfig,
    blocks: list[nn.Module],
    default_param_dtype: torch.dtype,
    default_reduce_dtype: torch.dtype,
    default_root_reshard: bool,
) -> nn.Module:
    """Shard safe blocks leaf-first, then the root exactly once."""
    param_dtype = _DTYPES[config.param_dtype] if config.param_dtype else default_param_dtype
    reduce_dtype = _DTYPES[config.reduce_dtype] if config.reduce_dtype else default_reduce_dtype
    policy_options = {
        "mesh": mesh,
        "mp_policy": MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype),
    }
    if config.cpu_offload:
        # Only pass offload_policy when it is actually requested: FSDP2's default
        # is OffloadPolicy() (no offload), and passing CPUOffloadPolicy
        # unconditionally would move every shard across PCIe on every step.
        policy_options["offload_policy"] = CPUOffloadPolicy(
            pin_memory=config.cpu_offload_pin_memory
        )
    modules = list(policy.modules())
    module_ids = {id(module) for module in modules}
    if len({id(block) for block in blocks}) != len(blocks):
        raise ValueError("fsdp blocks contain a duplicate module")
    if any(block is policy or id(block) not in module_ids for block in blocks):
        raise ValueError("fsdp blocks must be proper submodules of the policy")

    # Reversing module traversal visits descendants before their parents.
    selected = {id(block) for block in blocks}
    for block in reversed(modules[1:]):
        if id(block) in selected:
            fully_shard(
                block,
                **policy_options,
                reshard_after_forward=config.block_reshard_after_forward,
            )
    root_reshard = (
        default_root_reshard
        if config.root_reshard_after_forward is None
        else config.root_reshard_after_forward
    )
    fully_shard(policy, **policy_options, reshard_after_forward=root_reshard)
    if _is_rank_zero():
        # Report the EFFECTIVE values, not the config, so a yaml key that never
        # reached MixedPrecisionPolicy is visible in the log instead of silent.
        logger.info(
            f"[fsdp] sharded root={type(policy).__name__} blocks={len(blocks)} "
            f"param_dtype={param_dtype} reduce_dtype={reduce_dtype} "
            f"block_reshard_after_forward={config.block_reshard_after_forward} "
            f"root_reshard_after_forward={root_reshard} "
            f"(zero={'3' if root_reshard else '2'}) "
            f"cpu_offload={config.cpu_offload}"
        )
    return policy
