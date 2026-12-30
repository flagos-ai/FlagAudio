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

import pytest
import torch
import torchaudio

import flag_audio

from .performance_utils import GenericBenchmark


class VadBenchmark(GenericBenchmark):
    def set_more_shapes(self):
        return None


@pytest.mark.vad
def test_perf_vad():
    sample_rate = 16000

    def vad_input(shape, dtype, device):
        waveform = torch.randn(shape, device=device, dtype=dtype)
        waveform[..., : sample_rate // 4] = 0
        yield waveform, sample_rate

    bench = VadBenchmark(
        op_name="vad",
        input_fn=vad_input,
        torch_op=torchaudio.functional.vad,
        dtypes=[torch.float32],
    )
    bench.set_gems(flag_audio.ops.vad)
    bench.run()
