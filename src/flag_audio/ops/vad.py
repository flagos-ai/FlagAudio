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

"""Voice activity detection aligned with ``torchaudio.functional.vad``.

The two real FFTs are evaluated for all measurement windows in batches. Triton
kernels fuse spectral smoothing, adaptive noise estimation, cepstral reduction,
and trigger-point search without synchronizing the device for every window.
"""

import math
import warnings
from typing import Optional

import torch
import torchaudio
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _vad_spectrum_kernel(
    fft_real_ptr,
    fft_imag_ptr,
    cepstrum_ptr,
    cepstrum_window_ptr,
    state_ptr,
    n_frames,
    n_bins,
    fft_stride_c,
    fft_stride_f,
    fft_stride_b,
    spectrum_start,
    cepstrum_stride_c,
    cepstrum_stride_f,
    noise_up_mult,
    noise_down_mult,
    noise_reduction_amount,
    measure_smooth_mult,
    boot_count_max,
    BLOCK_BINS: tl.constexpr,
):
    """Update per-channel spectral state and write windowed cepstrum input."""
    channel = tl.program_id(0)
    bin_block = tl.program_id(1)
    bins = bin_block * BLOCK_BINS + tl.arange(0, BLOCK_BINS)
    mask = bins < n_bins

    spectrum = tl.zeros([BLOCK_BINS], dtype=tl.float32)
    noise_spectrum = tl.zeros([BLOCK_BINS], dtype=tl.float32)
    cepstrum_window = tl.load(cepstrum_window_ptr + bins, mask=mask, other=0.0)
    fft_base = channel * fft_stride_c + spectrum_start * fft_stride_b
    cepstrum_base = channel * cepstrum_stride_c + spectrum_start
    state_offset = channel * n_bins + bins
    state_plane = tl.num_programs(0) * n_bins

    for frame in range(n_frames):
        fft_addr = fft_base + frame * fft_stride_f + bins * fft_stride_b
        real = tl.load(fft_real_ptr + fft_addr, mask=mask, other=0.0)
        imag = tl.load(fft_imag_ptr + fft_addr, mask=mask, other=0.0)
        magnitude = tl.sqrt(real * real + imag * imag)

        # The native boot counter increments from zero and becomes -1 after
        # boot_count_max. A negative boot_count_max therefore never terminates.
        boot_count = tl.where(
            (boot_count_max < 0) | (frame <= boot_count_max), frame, -1
        )
        # Avoid evaluating -1 / 0 after bootstrapping; tl.where evaluates
        # both branches before selecting the smoothed value.
        safe_boot_count = tl.maximum(boot_count, 0)
        boot_ratio = safe_boot_count / (1.0 + safe_boot_count)
        smooth_mult = tl.where(
            boot_count >= 0, boot_ratio, measure_smooth_mult
        )
        # Torchaudio performs these multiplications and additions in separate
        # kernels. Volatile scratch accesses prevent LLVM from contracting them
        # into FMAs, whose different rounding can move a VAD trigger boundary.
        # Barriers are required because the producer and consumer of a scratch
        # element may reside on different warps under Triton layout conversion.
        spectrum_product = spectrum * smooth_mult
        magnitude_product = magnitude * (1.0 - smooth_mult)
        tl.store(state_ptr + state_offset, spectrum_product, mask=mask)
        tl.store(state_ptr + state_plane + state_offset, magnitude_product, mask=mask)
        tl.debug_barrier()
        spectrum_product = tl.load(
            state_ptr + state_offset, mask=mask, other=0.0, volatile=True
        )
        magnitude_product = tl.load(
            state_ptr + state_plane + state_offset,
            mask=mask,
            other=0.0,
            volatile=True,
        )
        tl.debug_barrier()
        spectrum = spectrum_product + magnitude_product
        power = spectrum * spectrum

        noise_mult = tl.where(
            boot_count >= 0,
            0.0,
            tl.where(
                power > noise_spectrum, noise_up_mult, noise_down_mult
            ),
        )
        noise_product = noise_spectrum * noise_mult
        power_product = power * (1.0 - noise_mult)
        tl.store(state_ptr + state_offset, noise_product, mask=mask)
        tl.store(state_ptr + state_plane + state_offset, power_product, mask=mask)
        tl.debug_barrier()
        noise_product = tl.load(
            state_ptr + state_offset, mask=mask, other=0.0, volatile=True
        )
        power_product = tl.load(
            state_ptr + state_plane + state_offset,
            mask=mask,
            other=0.0,
            volatile=True,
        )
        tl.debug_barrier()
        noise_spectrum = noise_product + power_product
        reduction_product = noise_reduction_amount * noise_spectrum
        tl.store(state_ptr + state_offset, reduction_product, mask=mask)
        tl.debug_barrier()
        reduction_product = tl.load(
            state_ptr + state_offset, mask=mask, other=0.0, volatile=True
        )
        tl.debug_barrier()
        reduced = tl.sqrt(tl.maximum(power - reduction_product, 0.0))
        tl.store(
            cepstrum_ptr + cepstrum_base + frame * cepstrum_stride_f + bins,
            reduced * cepstrum_window,
            mask=mask,
        )


@triton.jit
def _vad_measure_kernel(
    fft_real_ptr,
    fft_imag_ptr,
    measures_ptr,
    n_frames,
    fft_stride_c,
    fft_stride_f,
    fft_stride_b,
    cepstrum_start,
    cepstrum_end,
    BLOCK_CEPSTRUM: tl.constexpr,
):
    """Reduce the second RFFT into one scalar measurement per window."""
    program = tl.program_id(0)
    channel = program // n_frames
    frame = program % n_frames
    bins = cepstrum_start + tl.arange(0, BLOCK_CEPSTRUM)
    mask = bins < cepstrum_end
    addr = (
        channel * fft_stride_c + frame * fft_stride_f + bins * fft_stride_b
    )
    real = tl.load(fft_real_ptr + addr, mask=mask, other=0.0)
    imag = tl.load(fft_imag_ptr + addr, mask=mask, other=0.0)
    magnitude = tl.sqrt(real * real + imag * imag)
    result = tl.sum(magnitude * magnitude)
    measurement = tl.where(
        result > 0.0,
        tl.maximum(21.0 + tl.log(result / (cepstrum_end - cepstrum_start)), 0.0),
        0.0,
    )
    tl.store(measures_ptr + program, measurement)


@triton.jit
def _vad_trigger_kernel(
    measures_ptr,
    history_ptr,
    mean_ptr,
    output_ptr,
    n_channels,
    n_frames,
    measures_len,
    measure_period,
    measure_len,
    samples_len,
    fixed_pre_trigger_len,
    input_len,
    trigger_level,
    trigger_mult,
    gap_len,
):
    """Reproduce the sequential cross-channel trigger and history search."""
    has_triggered = 0
    num_measures_to_flush = 0
    measures_index = 0
    output_start = 0

    for frame in range(n_frames):
        if has_triggered == 0:
            for channel in range(n_channels):
                measurement = tl.load(measures_ptr + channel * n_frames + frame)
                tl.store(
                    history_ptr + channel * measures_len + measures_index,
                    measurement,
                )
                old_mean = tl.load(mean_ptr + channel)
                new_mean = (
                    old_mean * trigger_mult + measurement * (1.0 - trigger_mult)
                )
                tl.store(mean_ptr + channel, new_mean)
                has_triggered = tl.where(
                    new_mean >= trigger_level, 1, has_triggered
                )

                if has_triggered != 0:
                    k = measures_index
                    j_trigger = measures_len
                    j_zero = measures_len
                    for j in range(measures_len):
                        previous = tl.load(history_ptr + channel * measures_len + k)
                        if (previous >= trigger_level) & (
                            j <= j_trigger + gap_len
                        ):
                            j_zero = j
                            j_trigger = j
                        elif (previous == 0.0) & (j_trigger >= j_zero):
                            j_zero = j
                        k = (k + measures_len - 1) % measures_len
                    j = tl.minimum(measures_len - 1, j_zero)
                    num_measures_to_flush = tl.minimum(
                        tl.maximum(num_measures_to_flush, j), measures_len
                    )

            measures_index = (measures_index + 1) % measures_len
            if has_triggered != 0:
                flushed_len = (
                    measures_len - num_measures_to_flush
                ) * measure_period
                output_start = tl.maximum(
                    measure_len
                    + frame * measure_period
                    - samples_len
                    + flushed_len,
                    0,
                )

    output_start = tl.where(has_triggered != 0, output_start, 0)
    output_len = tl.where(
        has_triggered != 0,
        input_len - output_start,
        tl.where(
            input_len >= fixed_pre_trigger_len, fixed_pre_trigger_len, input_len
        ),
    )
    tl.store(output_ptr, output_start)
    tl.store(output_ptr + 1, output_len)


def vad(
    waveform: torch.Tensor,
    sample_rate: int,
    trigger_level: float = 7.0,
    trigger_time: float = 0.25,
    search_time: float = 1.0,
    allowed_gap: float = 0.25,
    pre_trigger_time: float = 0.0,
    boot_time: float = 0.35,
    noise_up_time: float = 0.1,
    noise_down_time: float = 0.01,
    noise_reduction_amount: float = 1.35,
    measure_freq: float = 20.0,
    measure_duration: Optional[float] = None,
    measure_smooth_time: float = 0.4,
    hp_filter_freq: float = 50.0,
    lp_filter_freq: float = 6000.0,
    hp_lifter_freq: float = 150.0,
    lp_lifter_freq: float = 2000.0,
) -> torch.Tensor:
    """Trim silence before the first detected voice activity.

    Args and output semantics match ``torchaudio.functional.vad``. Multi-channel
    inputs are trimmed to the earliest activity detected in any channel.
    """
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("waveform must be a torch.Tensor")
    if search_time <= 0:
        raise ValueError("search_time must be greater than 0.")
    if waveform.device.type == "cpu":
        return torchaudio.functional.vad(
            waveform,
            sample_rate,
            trigger_level,
            trigger_time,
            search_time,
            allowed_gap,
            pre_trigger_time,
            boot_time,
            noise_up_time,
            noise_down_time,
            noise_reduction_amount,
            measure_freq,
            measure_duration,
            measure_smooth_time,
            hp_filter_freq,
            lp_filter_freq,
            hp_lifter_freq,
            lp_lifter_freq,
        )

    if waveform.ndim > 2:
        warnings.warn(
            "Expected input tensor dimension of 1 for single channel"
            f" or 2 for multi-channel. Got {waveform.ndim} instead. "
            "Batch semantics is not supported. "
            "Please refer to https://github.com/pytorch/audio/issues/1348"
            " and https://github.com/pytorch/audio/issues/1468."
        )

    measure_duration = (
        2.0 / measure_freq if measure_duration is None else measure_duration
    )
    measure_len = int(sample_rate * measure_duration + 0.5)
    dft_len = 16
    while dft_len < measure_len:
        dft_len *= 2
    measure_period = int(sample_rate / measure_freq + 0.5)
    measures_len = math.ceil(search_time * measure_freq)
    search_pre_trigger_len = measures_len * measure_period
    gap_len = int(allowed_gap * measure_freq + 0.5)
    fixed_pre_trigger_len = int(pre_trigger_time * sample_rate + 0.5)
    samples_len = fixed_pre_trigger_len + search_pre_trigger_len + measure_len

    spectrum_start = max(int(hp_filter_freq / sample_rate * dft_len + 0.5), 1)
    spectrum_end = min(
        int(lp_filter_freq / sample_rate * dft_len + 0.5), dft_len // 2
    )
    cepstrum_start = math.ceil(sample_rate * 0.5 / lp_lifter_freq)
    cepstrum_end = min(
        math.floor(sample_rate * 0.5 / hp_lifter_freq), dft_len // 4
    )
    if cepstrum_end <= cepstrum_start:
        raise ValueError(
            "Expected cepstrum_start to be smaller than cepstrum_end."
            f"Found: cepstrum_start: {cepstrum_start}, cepstrum_end: {cepstrum_end}."
        )

    device = waveform.device
    original_shape = waveform.shape
    waveform_2d = waveform.reshape(-1, original_shape[-1])
    n_channels, input_len = waveform_2d.shape
    if input_len > measure_len:
        n_frames = (input_len - measure_len + measure_period - 1) // measure_period
    else:
        n_frames = 0

    if n_channels == 0 or n_frames == 0:
        output_len = (
            fixed_pre_trigger_len
            if input_len >= fixed_pre_trigger_len
            else input_len
        )
        return waveform[..., :output_len]

    with torch_device_fn.device(device):
        spectrum_window = torch.hann_window(
            measure_len, dtype=torch.float32, device=device
        ).mul_(2.0 / math.sqrt(float(measure_len)))
        cepstrum_window = torch.hann_window(
            spectrum_end - spectrum_start, dtype=torch.float32, device=device
        ).mul_(2.0 / math.sqrt(float(spectrum_end - spectrum_start)))

        frames = waveform_2d.unfold(-1, measure_len, measure_period)[
            ..., :n_frames, :
        ]
        # Torchaudio multiplies FP64 samples by the FP32 window before storing
        # them in its FP32 FFT buffer. Preserve that rounding order for FP64.
        if waveform.dtype == torch.float64:
            windowed = (frames * spectrum_window).to(torch.float32)
        else:
            windowed = frames.to(torch.float32) * spectrum_window
        spectrum_fft = torch.fft.rfft(windowed, n=dft_len)
        cepstrum = torch.zeros(
            (n_channels, n_frames, dft_len // 2),
            dtype=torch.float32,
            device=device,
        )
        n_bins = spectrum_end - spectrum_start
        block_bins = triton.next_power_of_2(n_bins)
        scratch = torch.empty(
            (2, n_channels, n_bins), dtype=torch.float32, device=device
        )
        _vad_spectrum_kernel[(n_channels, triton.cdiv(n_bins, block_bins))](
            spectrum_fft.real,
            spectrum_fft.imag,
            cepstrum,
            cepstrum_window,
            scratch,
            n_frames,
            n_bins,
            spectrum_fft.real.stride(0),
            spectrum_fft.real.stride(1),
            spectrum_fft.real.stride(2),
            spectrum_start,
            cepstrum.stride(0),
            cepstrum.stride(1),
            math.exp(-1.0 / (noise_up_time * measure_freq)),
            math.exp(-1.0 / (noise_down_time * measure_freq)),
            noise_reduction_amount,
            math.exp(-1.0 / (measure_smooth_time * measure_freq)),
            int(boot_time * measure_freq - 0.5),
            BLOCK_BINS=block_bins,
            num_warps=4,
        )

        cepstrum_fft = torch.fft.rfft(cepstrum)
        measures = torch.empty(
            (n_channels, n_frames), dtype=torch.float32, device=device
        )
        block_cepstrum = triton.next_power_of_2(cepstrum_end - cepstrum_start)
        _vad_measure_kernel[(n_channels * n_frames,)](
            cepstrum_fft.real,
            cepstrum_fft.imag,
            measures,
            n_frames,
            cepstrum_fft.real.stride(0),
            cepstrum_fft.real.stride(1),
            cepstrum_fft.real.stride(2),
            cepstrum_start,
            cepstrum_end,
            BLOCK_CEPSTRUM=block_cepstrum,
        )

        history = torch.zeros(
            (n_channels, measures_len), dtype=torch.float32, device=device
        )
        mean = torch.zeros(n_channels, dtype=torch.float32, device=device)
        start_and_len = torch.empty(2, dtype=torch.int64, device=device)
        _vad_trigger_kernel[(1,)](
            measures,
            history,
            mean,
            start_and_len,
            n_channels,
            n_frames,
            measures_len,
            measure_period,
            measure_len,
            samples_len,
            fixed_pre_trigger_len,
            input_len,
            trigger_level,
            math.exp(-1.0 / (trigger_time * measure_freq)),
            gap_len,
            num_warps=1,
        )

    # The output shape is data dependent, but only one device synchronization is
    # needed after all windows have been evaluated.
    start, output_len = start_and_len.cpu().tolist()
    return waveform[..., start : start + output_len].reshape(
        original_shape[:-1] + (output_len,)
    )
