# GR00T N1.7 Training Example

Fine-tune NVIDIA Isaac GR00T N1.7 on a LeRobot-format dataset with FlagOS-Robo.

## What differs from N1.5

N1.7 is not a reskin of N1.5. The differences below change the configuration,
each one verified by reading the ported upstream source under
`flagos_robo/models/vla/gr00t_n1_7/`:

| Axis | N1.5 | N1.7 | Source |
| --- | --- | --- | --- |
| VLM backbone | Eagle 2 | Cosmos-Reason2-2B / Qwen3-VL | `gr00t_n1d7.py:482` |
| VLM input tensors | `eagle_*` | `input_ids`, `attention_mask`, `pixel_values`, `image_grid_thw` | `modules/qwen3_backbone.py:146-147` |
| `state_mask` | produced and consumed | removed entirely | `gr00t_n1d7.py` reads only `embodiment_id`/`state`/`action`/`action_mask` |
| `chunk_size` default | 16 | 40 | `configuration_gr00t_n1_7.py:91` |
| `max_state_dim` / `max_action_dim` | 64 / 32 | 132 / 132 | `configuration_gr00t_n1_7.py:86-87` |
| Action-head tune flags | `tune_projector`, `tune_diffusion_model` | plus `tune_vlln` | `gr00t_n1d7.py:112-114` |
| Backbone tune flags | `tune_llm`, `tune_visual` | plus `tune_top_llm_layers` | `modules/qwen3_backbone.py:104` |
| `fsdp_units()` on backbone | backbone provides it | backbone does not — assembled FlagOS-side in `modeling_gr00t_n1_7.py:209` | no `def fsdp_units` in `modules/qwen3_backbone.py` |
| New third-party dependency | — | `diffusers` (via `modules/dit.py`) | `modules/dit.py:25-28` |

## Gated checkpoint

The Cosmos-Reason2-2B backbone lives in a gated HuggingFace repo. Request
access on the model page first, then either export `HF_TOKEN` in the launching
shell or set `train.model.hf_access_token` in the config. Those values are
folded into the kwargs dict that upstream passes to `from_pretrained`
(`configuration_gr00t_n1_7.py:143-159`).

For a fully offline run, pre-download the weights and set:

```yaml
model:
  checkpoint_dir: /workspace/models/nvidia/GR00T-N1.7
  hf_local_files_only: true
  hf_cache_dir: /workspace/.cache/huggingface
```

## Layout

```
examples/gr00t_n1_7/
├── README.md
└── conf/
    ├── train.yaml              # experiment level: runner, env, entrypoint
    └── train/
        └── gr00t_n1_7.yaml     # task level: system / model / data
```

`conf/train.yaml` selects the task config through Hydra's `defaults` list and
names the entrypoint. `conf/train/gr00t_n1_7.yaml` holds everything the
training process itself reads.

## Launch

```bash
export FLAGOS_CHECKPOINT_DIR=/workspace/models/nvidia/GR00T-N1.7
export FLAGOS_DATA_PATH=/workspace/datasets/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot/
export HF_TOKEN=hf_...

python run.py --config-path examples/gr00t_n1_7/conf --config-name train
```

## How `model_name` routes the config

`model_name: gr00t_n1_7` is what selects the model class. It passes through two
independent gates:

1. `ModelConfig.validate_model_name` checks it against a `valid_names` list
   (`flagos_robo/train/train_config.py:305`). A name missing from that list is
   rejected by pydantic before dispatch is ever reached.
2. Dispatch normalizes it with `replace("_", "").lower()` and compares against
   the registry key (`flagos_robo/models/vla/pretrained_config.py:180-183`),
   giving `gr00t_n1_7` → `gr00tn17` → `Gr00tN17Config`.

## Memory notes

`batch_size` is 16 here against N1.5's 32. `chunk_size` rose from 16 to 40 and
the state/action padding from 64/32 to 132/132, so each sample carries a longer
action trajectory. Raise it only after watching peak memory on your own
hardware.

The upstream defaults freeze the VLM (`tune_llm: false`, `tune_visual: false`)
and train only the projector, the diffusion head and the VL layernorm. Set
`tune_top_llm_layers: N` to unfreeze the last `N` LLM layers without unfreezing
the whole language tower.

## Verification

```bash
python3 robo_file/_ops/verify_n17_examples.py --root FlagOS-Robo
```

Three checks:

- **C1** — every `model.*` key in the YAML is actually read by
  `Gr00tN17Config.from_train_config`. This matters because `ModelConfig` sets
  `extra: "allow"` (`flagos_robo/train/train_config.py:269-272`), so a
  misspelled or stale key is silently swallowed instead of raising.
- **C2** — `model_name` resolves through both gates described above.
- **C3** — every `registry_name` in the processor chain is registered
  somewhere in the repo.
