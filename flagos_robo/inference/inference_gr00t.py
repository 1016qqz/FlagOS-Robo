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

import argparse

import torch
from omegaconf import DictConfig, OmegaConf

from flagos_robo.inference.utils.input_loading import load_image, load_state_from_file
from flagos_robo.logger import logger
from flagos_robo.models.utils.constants import ACTION, OBS_STATE
from flagos_robo.models.vla import TrainablePolicy
from flagos_robo.models.vla.pretrained_config import PreTrainedConfig
from flagos_robo.platforms import get_platform  # noqa: F401
from flagos_robo.train.processor import PolicyProcessorPipeline
from flagos_robo.train.processor.pipeline import get_device_override


def _register_policy(model_variant: str) -> str:
    variant = model_variant.replace("_", "").lower()
    if variant == "gr00tn15":
        import flagos_robo.models.vla.gr00t_n1_5
        import flagos_robo.models.vla.gr00t_n1_5.processor_gr00t

        return "Gr00tN15"
    if variant == "gr00tn17":
        import flagos_robo.models.vla.gr00t_n1_7
        import flagos_robo.models.vla.gr00t_n1_7.processor_gr00t_n1_7  # noqa: F401

        return "Gr00tN17"
    raise ValueError(
        f"Invalid model_variant: {model_variant}. Must be 'gr00t_n1_5' or 'gr00t_n1_7'"
    )


def run_inference(config_path: str) -> torch.Tensor:
    """Run inference with a native FlagOS GR00T N1.5 or N1.7 checkpoint."""
    logger.info(f"Loading config from {config_path}...")
    cfg = OmegaConf.load(config_path)
    assert isinstance(cfg, DictConfig)

    engine_cfg = cfg.get("engine", {})
    generate_cfg = cfg.get("generate", {})
    pretrained_path = engine_cfg.model
    device = engine_cfg.get("device", "cpu")
    expected_type = _register_policy(engine_cfg.get("model_variant", ""))

    policy_config = PreTrainedConfig.from_pretrained(pretrained_path)
    if policy_config._type_name != expected_type:
        raise ValueError(
            f"Checkpoint type '{policy_config._type_name}' does not match "
            f"model_variant '{engine_cfg.model_variant}'"
        )

    logger.info(f"Loading {expected_type} model from {pretrained_path}...")
    policy = TrainablePolicy.from_pretrained(pretrained_path, device=device, config=policy_config)
    policy.eval()
    logger.info(f"{expected_type} model loaded successfully")

    preprocessor_overrides = get_device_override(device)
    rename_map = generate_cfg.get("rename_map")
    if rename_map:
        preprocessor_overrides["rename_observations_processor"] = {"rename_map": rename_map}

    preprocessor = PolicyProcessorPipeline.from_pretrained(
        pretrained_path,
        config_filename="policy_preprocessor.json",
        overrides=preprocessor_overrides,
    )
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        pretrained_path,
        config_filename="policy_postprocessor.json",
    )

    batch = {}
    for image_key, image_path in generate_cfg.images.items():
        image = load_image(image_path)
        batch[image_key] = image
        logger.info(f"Loaded image: {image_key} from {image_path} with shape {image.shape}")

    state = load_state_from_file(generate_cfg.state_path)
    batch[OBS_STATE] = state
    logger.info(f"Loaded state with shape: {state.shape}")

    with open(generate_cfg.task_path, "r", encoding="utf-8") as f:
        prompt = f.read().strip()
    batch["task"] = [prompt]
    logger.info(f"Loaded task prompt: '{prompt}'")

    logger.info("Preprocessing batch...")
    batch = preprocessor(batch)

    logger.info("Running inference...")
    with torch.no_grad():
        action = policy.predict_action(batch)

    logger.info("Applying postprocessor...")
    action = postprocessor(action)[ACTION]
    logger.info(f"Final action shape: {action.shape}")
    logger.info(f"Final action: {action}")
    return action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", type=str, required=True, help="Path to config YAML file")
    args = parser.parse_args()
    run_inference(config_path=args.config_path)


if __name__ == "__main__":
    main()
