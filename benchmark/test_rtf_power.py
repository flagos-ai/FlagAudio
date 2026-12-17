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


class RtfPowerBenchmark(GenericBenchmark):
    def set_more_shapes(self):
        return []


@pytest.mark.rtf_power
def test_perf_rtf_power():
    def rtf_power_input(shape, dtype, device):
        channels = shape[-1]
        speech = torch.randn(shape, device=device, dtype=dtype)
        noise = torch.randn(shape, device=device, dtype=dtype)
        psd_s = (speech @ speech.mH) / channels
        psd_n = (noise @ noise.mH) / channels + 0.5 * torch.eye(
            channels, device=device, dtype=dtype
        )
        yield psd_s, psd_n, 0

    dtypes = [torch.complex64]
    if flag_audio.runtime.device.support_fp64:
        dtypes.append(torch.complex128)
    bench = RtfPowerBenchmark(
        op_name="rtf_power",
        input_fn=rtf_power_input,
        torch_op=torchaudio.functional.rtf_power,
        dtypes=dtypes,
    )
    bench.set_gems(flag_audio.ops.rtf_power)
    bench.run()
