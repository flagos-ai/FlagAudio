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

import importlib
import math

import pytest
import torch
import torchaudio

import flag_audio

from . import accuracy_utils as utils


pytestmark = pytest.mark.vad

_DTYPES = [
    torch.float16,
    torch.float32,
    pytest.param(
        torch.float64,
        marks=pytest.mark.skipif(
            not flag_audio.runtime.device.support_fp64,
            reason="The current backend does not support FP64.",
        ),
    ),
]


def _assert_vad_equal(waveform, sample_rate=16000, **kwargs):
    reference = torchaudio.functional.vad(
        utils.to_reference(waveform), sample_rate, **kwargs
    )
    result = flag_audio.ops.vad(waveform, sample_rate, **kwargs)
    assert result.shape == reference.shape
    assert result.dtype == reference.dtype
    assert result.device == waveform.device
    utils.gems_assert_equal(result, reference)


@pytest.mark.parametrize("shape", [(16000,), (48000,), (2, 48000), (3, 16000)])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_vad_random(shape, dtype):
    torch.manual_seed(0)
    waveform = torch.randn(shape, dtype=dtype, device=flag_audio.device)
    _assert_vad_equal(waveform)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pre_trigger_time": 0.05},
        {
            "trigger_level": 5.0,
            "trigger_time": 0.1,
            "search_time": 0.5,
            "allowed_gap": 0.1,
        },
        {"measure_duration": 0.05, "measure_freq": 25.0, "boot_time": 0.2},
        {
            "hp_filter_freq": 100.0,
            "lp_filter_freq": 5000.0,
            "hp_lifter_freq": 200.0,
            "lp_lifter_freq": 1500.0,
        },
    ],
)
def test_vad_parameters(kwargs):
    torch.manual_seed(3)
    waveform = torch.randn(48000, device=flag_audio.device)
    _assert_vad_equal(waveform, **kwargs)


@pytest.mark.parametrize("pre_trigger_time", [0.0, 0.05])
def test_vad_silence(pre_trigger_time):
    waveform = torch.zeros(2, 16000, device=flag_audio.device)
    _assert_vad_equal(waveform, pre_trigger_time=pre_trigger_time)


@pytest.mark.parametrize("length", [1, 1599, 1600, 1601, 2400, 2401])
def test_vad_short_input(length):
    waveform = torch.randn(2, length, device=flag_audio.device)
    _assert_vad_equal(waveform)


def test_vad_noncontiguous_input():
    waveform = torch.randn(2, 32000, device=flag_audio.device)[:, ::2]
    assert not waveform.is_contiguous()
    _assert_vad_equal(waveform)


def test_vad_empty_channels():
    waveform = torch.empty(0, 16000, device=flag_audio.device)
    _assert_vad_equal(waveform)


def test_vad_multidimensional_warning():
    waveform = torch.randn(2, 3, 24000, device=flag_audio.device)
    with pytest.warns(UserWarning, match="Batch semantics is not supported"):
        reference = torchaudio.functional.vad(
            utils.to_reference(waveform), 16000
        )
    with pytest.warns(UserWarning, match="Batch semantics is not supported"):
        result = flag_audio.ops.vad(waveform, 16000)
    utils.gems_assert_equal(result, reference)


def test_vad_cpu_fallback():
    waveform = torch.randn(16000)
    result = flag_audio.ops.vad(waveform, 16000)
    reference = torchaudio.functional.vad(waveform, 16000)
    torch.testing.assert_close(result, reference, rtol=0.0, atol=0.0)


def test_vad_invalid_cepstrum_range():
    waveform = torch.randn(16000, device=flag_audio.device)
    with pytest.raises(ValueError, match="Expected cepstrum_start"):
        flag_audio.ops.vad(
            waveform,
            16000,
            hp_lifter_freq=8000.0,
            lp_lifter_freq=8000.0,
        )


@pytest.mark.parametrize("active_starts", [(4000, 16000), (16000, 4000)])
def test_vad_multichannel_activity(active_starts):
    waveform = torch.zeros(2, 48000, device=flag_audio.device)
    t = torch.arange(48000, device=flag_audio.device) / 16000
    tone = 0.5 * torch.sin(2 * math.pi * 220 * t)
    for channel, start in enumerate(active_starts):
        waveform[channel, start:] = tone[start:]
    _assert_vad_equal(waveform)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e-1])
def test_vad_low_amplitude_noise(scale):
    torch.manual_seed(7)
    waveform = scale * torch.randn(2, 48000, device=flag_audio.device)
    _assert_vad_equal(waveform)


@pytest.mark.parametrize("sample_rate", [8000, 16000, 32000, 48000])
def test_vad_sample_rate(sample_rate):
    torch.manual_seed(sample_rate)
    waveform = torch.randn(sample_rate * 3, device=flag_audio.device)
    _assert_vad_equal(waveform, sample_rate=sample_rate)


@pytest.mark.parametrize("search_time", [0.0, -0.1])
def test_vad_invalid_search_time(search_time):
    for device in [flag_audio.device, "cpu"]:
        waveform = torch.randn(16000, device=device)
        with pytest.raises(ValueError, match="search_time must be greater than 0"):
            flag_audio.ops.vad(waveform, 16000, search_time=search_time)


def test_vad_trigger_multichannel_full_history():
    """The second channel keeps a full, non-zero, below-threshold history."""
    vad_module = importlib.import_module("flag_audio.ops.vad")
    n_frames = 21
    measures_len = 20
    measures = torch.ones(2, n_frames, device=flag_audio.device)
    measures[0, -1] = 100.0
    history = torch.zeros(2, measures_len, device=flag_audio.device)
    mean = torch.zeros(2, device=flag_audio.device)
    output = torch.empty(2, dtype=torch.int64, device=flag_audio.device)
    vad_module._vad_trigger_kernel[(1,)](
        measures,
        history,
        mean,
        output,
        2,
        n_frames,
        measures_len,
        800,
        1600,
        17600,
        0,
        48000,
        7.0,
        math.exp(-0.2),
        5,
        num_warps=1,
    )
    # Torchaudio clamps the final loop index to measures_len - 1. Without
    # that clamp the second channel flushes one extra measure and starts at 0.
    assert output.cpu().tolist() == [800, 47200]


def test_vad_spectrum_boot_zero_multiwarp():
    """Boot-stage noise equals power, so every reduced bin must be zero."""
    vad_module = importlib.import_module("flag_audio.ops.vad")
    measure_len = 800
    dft_len = 1024
    spectrum_start = 6
    spectrum_end = 512
    n_bins = spectrum_end - spectrum_start
    torch.manual_seed(8000)
    samples = torch.randn(measure_len, device=flag_audio.device)
    spectrum_window = (
        torch.full(
            (measure_len,), 2.0 / math.sqrt(measure_len), device=flag_audio.device
        )
        * torch.hann_window(measure_len, device=flag_audio.device)
    )
    cepstrum_window = (
        torch.full(
            (n_bins,),
            2.0 / math.sqrt(spectrum_end - spectrum_start),
            device=flag_audio.device,
        )
        * torch.hann_window(n_bins, device=flag_audio.device)
    )
    fft = torch.fft.rfft(samples * spectrum_window, n=dft_len).reshape(1, 1, -1)
    cepstrum = torch.zeros(1, 1, dft_len // 2, device=flag_audio.device)
    scratch = torch.empty(2, 1, n_bins, device=flag_audio.device)
    vad_module._vad_spectrum_kernel[(1, 1)](
        fft.real,
        fft.imag,
        cepstrum,
        cepstrum_window,
        scratch,
        1,
        n_bins,
        fft.real.stride(0),
        fft.real.stride(1),
        fft.real.stride(2),
        spectrum_start,
        cepstrum.stride(0),
        cepstrum.stride(1),
        math.exp(-0.5),
        math.exp(-5.0),
        1.35,
        math.exp(-0.125),
        6,
        BLOCK_BINS=512,
        num_warps=4,
    )
    assert torch.count_nonzero(cepstrum).item() == 0
