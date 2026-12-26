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

"""CPU checks for offline GR00T inference without checkpoints or image transforms."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf

from flagos_robo.inference import inference_gr00t
from flagos_robo.inference.utils.input_loading import load_state_from_file


def test_load_state_preserves_batch_and_dtype(tmp_path):
    path = tmp_path / "state.pt"
    state = torch.tensor([[1.25, -2.0]], dtype=torch.float64)
    torch.save(state, path)
    actual = load_state_from_file(str(path))
    torch.testing.assert_close(actual, state)


def test_invalid_variant_rejected_before_loading_checkpoint():
    with pytest.raises(ValueError, match="Invalid model_variant"):
        inference_gr00t._register_policy("unknown")


def test_checkpoint_mismatch_stops_before_loading_weights(tmp_path, monkeypatch):
    config = tmp_path / "inference.yaml"
    OmegaConf.save({"engine": {"model": "checkpoint", "model_variant": "gr00t_n1_7"}}, config)
    register = Mock(return_value="Gr00tN17")
    monkeypatch.setattr(inference_gr00t, "_register_policy", register)
    read_config = Mock(return_value=SimpleNamespace(_type_name="Gr00tN15"))
    monkeypatch.setattr(inference_gr00t.PreTrainedConfig, "from_pretrained", read_config)
    load_policy = Mock()
    monkeypatch.setattr(inference_gr00t.TrainablePolicy, "from_pretrained", load_policy)

    with pytest.raises(ValueError, match="Gr00tN15.*gr00t_n1_7"):
        inference_gr00t.run_inference(str(config))

    register.assert_called_once_with("gr00t_n1_7")
    read_config.assert_called_once_with("checkpoint")
    load_policy.assert_not_called()
