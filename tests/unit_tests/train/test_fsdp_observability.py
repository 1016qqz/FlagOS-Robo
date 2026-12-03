"""FSDP observability and CPU-offload wiring contracts.

Two classes of defect these cover:

1. A silent topology/precision resolution. ``shard_degree: -1`` and an absent
   ``reduce_dtype`` are both valid states, so a wrong value resolves to
   *something* and the run proceeds. Without a rank-0 log line naming the
   EFFECTIVE degrees/dtypes there is nothing in the job output to compare
   against the intended config.
2. A config knob that never reaches ``fully_shard``. The chain is
   yaml -> FSDPConfig -> apply_fsdp -> shard_policy -> fully_shard, and reading
   the code proves nothing about the last hop. The only valid oracle is to
   patch ``fully_shard`` and read the argument it actually received.
"""

import logging
from unittest.mock import patch

import pytest
from pydantic import ValidationError

torch = pytest.importorskip("torch")
nn = torch.nn

from flagos_robo.train.train_config import FSDPConfig
from flagos_robo.train.utils.fsdp import (
    FSDPTopology,
    build_fsdp_mesh,
    resolve_topology,
    shard_policy,
)


def _shard(model, config, **overrides):
    """Run shard_policy with fully_shard patched; return the recorded calls."""
    calls = []
    kwargs = dict(
        mesh=object(),
        config=config,
        blocks=[],
        default_param_dtype=torch.bfloat16,
        default_reduce_dtype=torch.float32,
        default_root_reshard=False,
    )
    kwargs.update(overrides)
    with patch("flagos_robo.train.utils.fsdp.fully_shard") as wrap:
        wrap.side_effect = lambda module, **kw: calls.append((module, kw))
        shard_policy(model, **kwargs)
    return calls


@pytest.fixture
def fsdp_caplog(caplog):
    """flagos_robo.logger.logger is a wrapper; the stdlib Logger is its .logger
    attribute and it sets propagate=False (logger.py:25), so caplog's root
    handler never sees the records. Flip propagate for the duration of the test.
    """
    from flagos_robo.logger import logger as robo_logger

    std_logger = robo_logger.logger
    previous = std_logger.propagate
    std_logger.propagate = True
    caplog.set_level(logging.INFO, logger=std_logger.name)
    yield caplog
    std_logger.propagate = previous


def test_resolve_topology_logs_requested_and_effective_degrees(fsdp_caplog):
    """``-1`` must not resolve silently: the log names requested AND effective."""
    resolve_topology(FSDPConfig(shard_degree=-1, replicate_degree=2), 8)
    line = next(r.getMessage() for r in fsdp_caplog.records if "[fsdp] topology" in r.getMessage())
    assert "world_size=8" in line
    # effective values, inferred from world_size
    assert "shard_degree=4" in line
    assert "replicate_degree=2" in line
    # and what the user actually asked for, so an unintended -1 is visible
    assert "requested -1" in line


def test_mesh_log_distinguishes_hsdp_2d_from_fsdp_1d(fsdp_caplog):
    """HSDP is invisible without this: a 2-D mesh must say so by name."""
    with patch("flagos_robo.train.utils.fsdp.init_device_mesh") as init_mesh:
        init_mesh.return_value.shape = (2, 4)
        init_mesh.return_value.mesh_dim_names = ("dp_replicate", "dp_shard")
        build_fsdp_mesh("cuda", FSDPTopology(shard_degree=4, replicate_degree=2))
    line = next(r.getMessage() for r in fsdp_caplog.records if "[fsdp] mesh" in r.getMessage())
    assert "mode=HSDP-2D" in line
    assert "shape=(2, 4)" in line
    assert "dim_names=('dp_replicate', 'dp_shard')" in line

    fsdp_caplog.clear()
    with patch("flagos_robo.train.utils.fsdp.init_device_mesh") as init_mesh:
        init_mesh.return_value.shape = (8,)
        init_mesh.return_value.mesh_dim_names = None
        build_fsdp_mesh("cuda", FSDPTopology(shard_degree=8, replicate_degree=1))
    line = next(r.getMessage() for r in fsdp_caplog.records if "[fsdp] mesh" in r.getMessage())
    assert "mode=FSDP-1D" in line


def test_shard_log_reports_effective_dtypes_and_zero_stage(fsdp_caplog):
    """The log must show the RESOLVED dtype, not the config, and the ZeRO stage."""
    model = nn.Sequential(nn.Linear(2, 2))
    _shard(
        model,
        FSDPConfig(reduce_dtype="bfloat16", root_reshard_after_forward=True),
    )
    line = next(r.getMessage() for r in fsdp_caplog.records if "[fsdp] sharded" in r.getMessage())
    assert "param_dtype=torch.bfloat16" in line
    # the knob won over default_reduce_dtype=float32
    assert "reduce_dtype=torch.bfloat16" in line
    assert "root_reshard_after_forward=True" in line
    assert "zero=3" in line
    assert "cpu_offload=False" in line


def test_cpu_offload_knob_reaches_fully_shard():
    """``fsdp.cpu_offload`` must arrive as a real CPUOffloadPolicy."""
    from torch.distributed.fsdp import CPUOffloadPolicy

    model = nn.Sequential(nn.Linear(2, 2))

    calls = _shard(model, FSDPConfig(cpu_offload=True, cpu_offload_pin_memory=False))
    policy = calls[-1][1]["offload_policy"]
    assert isinstance(policy, CPUOffloadPolicy)
    assert policy.pin_memory is False

    calls = _shard(model, FSDPConfig(cpu_offload=True))
    assert calls[-1][1]["offload_policy"].pin_memory is True

    # Default off: offload_policy must be ABSENT, not CPUOffloadPolicy(False).
    # FSDP2's own default is OffloadPolicy(); passing anything else changes the
    # memory path for every existing run.
    calls = _shard(model, FSDPConfig())
    assert "offload_policy" not in calls[-1][1]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"cpu_ofload": True},  # misspelled key
        {"cpu_offload_pinmemory": True},  # misspelled key
        {"cpu_offload": "yes_please"},  # not coercible to bool
    ],
)
def test_cpu_offload_typos_fail_loudly(bad_kwargs):
    """Mutation negative control for the new knob.

    ``cpu_offload`` defaults to False, so a typo would otherwise leave the run
    silently un-offloaded -- exactly the OOM the user was trying to avoid, with
    no error anywhere. extra=forbid must catch it at config-parse time.
    """
    with pytest.raises(ValidationError):
        FSDPConfig(**bad_kwargs)
