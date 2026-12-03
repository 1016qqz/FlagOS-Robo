"""FSDP topology and model-declared block plan contracts."""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

torch = pytest.importorskip("torch")
nn = torch.nn

from flagos_robo.train.train_config import FSDPConfig
from flagos_robo.train.utils.fsdp import resolve_topology, shard_policy


@pytest.mark.parametrize(
    ("shard", "replicate", "world", "expected"),
    [(-1, -1, 8, (8, 1)), (2, -1, 8, (2, 4)), (-1, 2, 8, (4, 2)), (1, 4, 4, (1, 4))],
)
def test_resolve_topology(shard, replicate, world, expected):
    topology = resolve_topology(
        FSDPConfig(shard_degree=shard, replicate_degree=replicate), world
    )
    assert (topology.shard_degree, topology.replicate_degree) == expected


@pytest.mark.parametrize("shard,replicate,world", [(3, -1, 8), (2, 2, 8), (0, 1, 8)])
def test_invalid_topology_fails_before_mesh(shard, replicate, world):
    with pytest.raises(ValueError):
        resolve_topology(FSDPConfig(shard_degree=shard, replicate_degree=replicate), world)


def test_blocks_are_sharded_leaf_first_and_root_once():
    model = nn.Sequential(nn.Sequential(nn.Linear(2, 2)), nn.Linear(2, 2))
    child = model[0]
    leaf = model[0][0]
    calls = []

    def record(module, **kwargs):
        calls.append((module, kwargs))

    with patch("flagos_robo.train.utils.fsdp.fully_shard", side_effect=record):
        shard_policy(
            model,
            mesh=object(),
            config=FSDPConfig(reduce_dtype="float32"),
            blocks=[child, leaf],
            default_param_dtype=torch.bfloat16,
            default_reduce_dtype=torch.bfloat16,
            default_root_reshard=True,
        )
    assert [module for module, _ in calls] == [leaf, child, model]
    assert calls[0][1]["reshard_after_forward"] is False
    assert calls[-1][1]["reshard_after_forward"] is True
    assert calls[-1][1]["mp_policy"].reduce_dtype == torch.float32


def test_root_or_duplicate_block_is_rejected():
    model = nn.Sequential(nn.Linear(2, 2))
    kwargs = dict(
        mesh=object(),
        config=FSDPConfig(),
        default_param_dtype=torch.bfloat16,
        default_reduce_dtype=torch.float32,
        default_root_reshard=False,
    )
    with patch("flagos_robo.train.utils.fsdp.fully_shard") as wrap:
        with pytest.raises(ValueError):
            shard_policy(model, blocks=[model], **kwargs)
        with pytest.raises(ValueError):
            shard_policy(model, blocks=[model[0], model[0]], **kwargs)
        wrap.assert_not_called()


@pytest.mark.parametrize(
    ("config_reduce", "default_reduce", "expected"),
    [
        # pi today: no fsdp block in the yaml, so the call-site default decides.
        (None, torch.float32, torch.float32),
        # The knob must win over the call-site default -- this is the saving path.
        ("bfloat16", torch.float32, torch.bfloat16),
        # gr00t today already reduces in bf16; an explicit fp32 must still win.
        (None, torch.bfloat16, torch.bfloat16),
        ("float32", torch.bfloat16, torch.float32),
    ],
)
def test_reduce_dtype_knob_reaches_root_mp_policy(config_reduce, default_reduce, expected):
    """``fsdp.reduce_dtype`` must reach the root unit's MixedPrecisionPolicy.

    The root unit is where it matters: with ``blocks=[]`` (pi's required shape)
    the single reduce-scatter staging buffer is allocated for the *whole*
    unsharded gradient set at ``reduce_dtype`` itemsize, independent of
    world_size. A silent regression anywhere in the
    yaml -> FSDPConfig -> apply_fsdp -> shard_policy chain would pin the buffer
    back to fp32 without any error, so assert the resolved value rather than
    trusting the wiring.
    """
    model = nn.Sequential(nn.Linear(2, 2))
    calls = []

    with patch("flagos_robo.train.utils.fsdp.fully_shard") as wrap:
        wrap.side_effect = lambda module, **kwargs: calls.append((module, kwargs))
        shard_policy(
            model,
            mesh=object(),
            config=FSDPConfig(reduce_dtype=config_reduce),
            blocks=[],
            default_param_dtype=torch.bfloat16,
            default_reduce_dtype=default_reduce,
            default_root_reshard=False,
        )

    # blocks=[] must produce exactly one wrap, on the root itself.
    assert [module for module, _ in calls] == [model]
    mp_policy = calls[-1][1]["mp_policy"]
    assert mp_policy.reduce_dtype == expected
    # The knob must not leak into compute precision.
    assert mp_policy.param_dtype == torch.bfloat16


def test_reduce_dtype_bf16_halves_staging_buffer_itemsize():
    """Guard the arithmetic the recommendation rests on: bf16 is half of fp32.

    The staging buffer is ``sum(padded_unsharded_numel) * reduce_dtype.itemsize``
    (torch ``foreach_reduce``), so the only term the knob moves is itemsize.
    """
    assert torch.float32.itemsize == 4
    assert torch.bfloat16.itemsize == 2


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"reduce_dtypo": "bfloat16"},  # misspelled key
        {"reduce_dtype": "bf16"},  # not one of the Literal spellings
        {"root_reshard_after_foward": True},  # misspelled key
    ],
)
def test_fsdp_config_rejects_unknown_or_bogus_keys(bad_kwargs):
    """A misspelled FSDP knob must fail loudly, not fall back to the default.

    Every FSDPConfig field has a valid "unset" state, so pydantic's default of
    ignoring extra keys would turn a typo into a silently slower or fatter run
    with no error anywhere in the logs.
    """
    with pytest.raises(ValidationError):
        FSDPConfig(**bad_kwargs)
