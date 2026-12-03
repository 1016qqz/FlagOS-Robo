"""Static guards for Gr00tN17.fsdp_units() attribute paths.

fsdp_units() walks upstream attribute paths behind ``getattr(..., None)``
guards.  That design is deliberate (an upstream rename must not crash import),
but it means a rename degrades sharding SILENTLY: the unit list just gets
shorter.  Two things therefore need pinning, and neither needs torch:

1. The entrypoint must call the asserting wrapper, not the raw accessor --
   otherwise the tripwire is dead code and the silent-undershard path is live.
2. Each attribute path fsdp_units() walks must still be a path the vendored
   upstream source actually uses.  If upstream renames
   ``action_head.model.transformer_blocks``, this test fails here rather than
   at a 200-GPU run that quietly shards one third of the model.

AST/text level only: the repo's torch is not importable in this test env.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_PKG = REPO_ROOT / "flagos_robo" / "models" / "vla" / "gr00t_n1_7"
MODELING = MODEL_PKG / "modeling_gr00t_n1_7.py"
ENTRYPOINT = REPO_ROOT / "flagos_robo" / "train" / "train_gr00t_n1_7.py"


def _read(path: Path) -> str:
    assert path.is_file(), f"missing file: {path}"
    return path.read_text(encoding="utf-8")


def test_both_fsdp_accessors_exist() -> None:
    """fsdp_units() and its asserting wrapper are both defined."""
    tree = ast.parse(_read(MODELING))
    names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    assert "fsdp_units" in names
    assert "assert_fsdp_units_nonempty" in names


def test_entrypoint_uses_asserting_accessor() -> None:
    """shard_policy must get the asserted list, so drift crashes loudly.

    Negative control: reverting line ~115 to ``policy.fsdp_units()`` makes
    this fail -- which is exactly the dead-tripwire bug this pins.
    """
    src = _read(ENTRYPOINT)
    assert "blocks=policy.assert_fsdp_units_nonempty()," in src, (
        "entrypoint passes a non-asserted unit list to shard_policy; "
        "upstream attribute drift would silently undershard"
    )
    live = [
        line
        for line in src.splitlines()
        if "blocks=policy.fsdp_units()" in line and not line.lstrip().startswith("#")
    ]
    assert not live, f"raw fsdp_units() still reaches shard_policy: {live}"


def test_action_head_dit_path_exists_upstream() -> None:
    """action_head.model.transformer_blocks: both hops verified in source."""
    head_src = _read(MODEL_PKG / "gr00t_n1d7.py")
    assert "self.model = DiT(" in head_src or "self.model = AlternateVLDiT(" in head_src
    dit_src = _read(MODEL_PKG / "modules" / "dit.py")
    assert "self.transformer_blocks = nn.ModuleList(" in dit_src


def test_backbone_language_model_layers_path_exists_upstream() -> None:
    """backbone.model.language_model.layers is read-written by upstream."""
    src = _read(MODEL_PKG / "modules" / "qwen3_backbone.py")
    assert "self.model.language_model.layers" in src


def test_backbone_visual_attr_exists_upstream() -> None:
    """backbone.model.visual exists; the block-list attr under it is probed
    with a ("blocks", "layers") fallback because Qwen3VL lives in
    transformers, not this repo (NOT VERIFIED which one hits)."""
    src = _read(MODEL_PKG / "modules" / "qwen3_backbone.py")
    assert "self.model.visual" in src
    modeling = _read(MODELING)
    assert 'for attr in ("blocks", "layers"):' in modeling, (
        "the visual block-list attribute must keep its fallback: the real "
        "name lives in transformers' Qwen3VL, not in this repo"
    )
