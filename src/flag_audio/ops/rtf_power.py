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

import math
from typing import Union

import torch
import torchaudio
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _complex_matvec(matrix_real, matrix_imag, vector_real, vector_imag):
    real = tl.sum(
        matrix_real * vector_real[None, :] - matrix_imag * vector_imag[None, :],
        axis=1,
    )
    imag = tl.sum(
        matrix_real * vector_imag[None, :] + matrix_imag * vector_real[None, :],
        axis=1,
    )
    return real, imag


@triton.jit
def _scale_pivot_components(pivot_real, pivot_imag, row_real, row_imag, scale):
    use_reciprocal = False
    if scale.dtype == tl.float64:
        # Keep both the scale and its reciprocal in the normal FP64 range.
        min_scale = tl.full((), 2.2250738585072014e-308, tl.float64)
        max_scale = tl.full((), 4.49423283715579e307, tl.float64)
        use_reciprocal = (scale >= min_scale) & (scale <= max_scale)
    if use_reciprocal:
        inverse_scale = 1.0 / scale
        scaled_real = pivot_real * inverse_scale
        scaled_imag = pivot_imag * inverse_scale
        scaled_row_real = row_real * inverse_scale
        scaled_row_imag = row_imag * inverse_scale
    else:
        scaled_real = pivot_real / scale
        scaled_imag = pivot_imag / scale
        scaled_row_real = row_real / scale
        scaled_row_imag = row_imag / scale
    return scaled_real, scaled_imag, scaled_row_real, scaled_row_imag


@triton.jit
def _rtf_power_kernel(
    speech_ptr,
    noise_ptr,
    reference_ptr,
    output_ptr,
    fallback_ptr,
    reference_index,
    n_freq,
    n_iter,
    pivot_tolerance,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
    DIAGONAL_LOADING: tl.constexpr,
    DIAG_EPS: tl.constexpr,
    USE_REFERENCE_TENSOR: tl.constexpr,
):
    matrix = tl.program_id(0).to(tl.int64)
    channels = tl.arange(0, BLOCK)
    rows = channels[:, None]
    cols = channels[None, :]
    offsets = 2 * (matrix * CHANNELS * CHANNELS + rows * CHANNELS + cols)
    in_bounds = (rows < CHANNELS) & (cols < CHANNELS)
    noise_real = tl.load(noise_ptr + offsets, in_bounds, other=0.0)
    noise_imag = tl.load(noise_ptr + offsets + 1, in_bounds, other=0.0)
    speech_real = tl.load(speech_ptr + offsets, in_bounds, other=0.0)
    speech_imag = tl.load(speech_ptr + offsets + 1, in_bounds, other=0.0)

    if DIAGONAL_LOADING:
        trace = tl.sum(tl.sum(tl.where(rows == cols, noise_real, 0.0), axis=1), axis=0)
        loading = trace * tl.full((), DIAG_EPS, noise_real.dtype) + 1.0e-8
        noise_real += tl.where((rows == cols) & in_bounds, loading, 0.0)

    noise_magnitude = tl.abs(noise_real) + tl.abs(noise_imag)
    minimum_pivot = pivot_tolerance.to(noise_real.dtype) * tl.max(
        tl.max(noise_magnitude, axis=1), axis=0
    )
    finite = (noise_magnitude < float("inf")) & (
        tl.abs(speech_real) + tl.abs(speech_imag) < float("inf")
    )
    needs_fallback = tl.min(tl.min(finite.to(tl.int32), axis=1), axis=0) == 0

    # Eliminate the noise matrix and apply the same row operations to the
    # speech matrix. Interleave their columns so both use the same row updates.
    augmented_real = tl.reshape(tl.join(noise_real, speech_real), (BLOCK, 2 * BLOCK))
    augmented_imag = tl.reshape(tl.join(noise_imag, speech_imag), (BLOCK, 2 * BLOCK))
    augmented_cols = tl.arange(0, 2 * BLOCK)[None, :]
    for step in range(CHANNELS):
        pivot_column = augmented_cols == 2 * step
        column_real = tl.sum(tl.where(pivot_column, augmented_real, 0.0), axis=1)
        column_imag = tl.sum(tl.where(pivot_column, augmented_imag, 0.0), axis=1)
        candidate = (channels >= step) & (channels < CHANNELS)
        magnitude = tl.abs(column_real) + tl.abs(column_imag)
        pivot_row = tl.argmax(tl.where(candidate, magnitude, -float("inf")), axis=0)
        pick_pivot = channels == pivot_row
        pick_step = channels == step
        pivot_real = tl.sum(tl.where(pick_pivot, column_real, 0.0), axis=0)
        pivot_imag = tl.sum(tl.where(pick_pivot, column_imag, 0.0), axis=0)
        pivot_size = tl.abs(pivot_real) + tl.abs(pivot_imag)
        usable_pivot = (pivot_size > minimum_pivot) & (pivot_size < float("inf"))
        needs_fallback |= ~usable_pivot

        # Scale the division by the larger component to avoid squaring a tiny
        # or huge pivot when computing its complex reciprocal.
        scale = tl.maximum(tl.abs(pivot_real), tl.abs(pivot_imag))
        scale = tl.where(usable_pivot, scale, 1.0)
        pivot_values_real = tl.sum(
            tl.where(pick_pivot[:, None], augmented_real, 0.0), axis=0
        )
        pivot_values_imag = tl.sum(
            tl.where(pick_pivot[:, None], augmented_imag, 0.0), axis=0
        )
        scaled_real, scaled_imag, pivot_values_real, pivot_values_imag = (
            _scale_pivot_components(
                pivot_real, pivot_imag, pivot_values_real, pivot_values_imag, scale
            )
        )
        scaled_real = tl.where(usable_pivot, scaled_real, 1.0)
        scaled_imag = tl.where(usable_pivot, scaled_imag, 0.0)
        denominator = scaled_real * scaled_real + scaled_imag * scaled_imag
        normalized_real = (
            pivot_values_real * scaled_real + pivot_values_imag * scaled_imag
        )
        normalized_imag = (
            pivot_values_imag * scaled_real - pivot_values_real * scaled_imag
        )
        if noise_real.dtype == tl.float64:
            # The scaled norm is near [1, 2], so one reciprocal per pivot can
            # replace the division of every real and imaginary row component.
            inverse_denominator = 1.0 / denominator
            normalized_real *= inverse_denominator
            normalized_imag *= inverse_denominator
        else:
            normalized_real /= denominator
            normalized_imag /= denominator

        step_real = tl.sum(tl.where(pick_step[:, None], augmented_real, 0.0), axis=0)
        step_imag = tl.sum(tl.where(pick_step[:, None], augmented_imag, 0.0), axis=0)
        moved_real = tl.where(pick_pivot[:, None], step_real[None, :], augmented_real)
        moved_imag = tl.where(pick_pivot[:, None], step_imag[None, :], augmented_imag)
        step_factor_real = tl.sum(tl.where(pick_step, column_real, 0.0), axis=0)
        step_factor_imag = tl.sum(tl.where(pick_step, column_imag, 0.0), axis=0)
        factor_real = tl.where(pick_pivot, step_factor_real, column_real)
        factor_imag = tl.where(pick_pivot, step_factor_imag, column_imag)
        updated_real = moved_real - (
            factor_real[:, None] * normalized_real[None, :]
            - factor_imag[:, None] * normalized_imag[None, :]
        )
        updated_imag = moved_imag - (
            factor_real[:, None] * normalized_imag[None, :]
            + factor_imag[:, None] * normalized_real[None, :]
        )
        augmented_real = tl.where(
            pick_step[:, None], normalized_real[None, :], updated_real
        )
        augmented_imag = tl.where(
            pick_step[:, None], normalized_imag[None, :], updated_imag
        )
        augmented_real = tl.where(
            pivot_column, pick_step[:, None].to(noise_real.dtype), augmented_real
        )
        augmented_imag = tl.where(pivot_column, 0.0, augmented_imag)

    if needs_fallback:
        tl.atomic_or(fallback_ptr, 1, sem="relaxed")
    else:
        phi_real = tl.split(tl.reshape(augmented_real, (BLOCK, BLOCK, 2)))[1]
        phi_imag = tl.split(tl.reshape(augmented_imag, (BLOCK, BLOCK, 2)))[1]
        vector_offsets = 2 * (matrix * CHANNELS + channels)
        if USE_REFERENCE_TENSOR:
            reference_offsets = 2 * ((matrix // n_freq) * CHANNELS + channels)
            ref_real = tl.load(
                reference_ptr + reference_offsets, channels < CHANNELS, other=0.0
            )
            ref_imag = tl.load(
                reference_ptr + reference_offsets + 1, channels < CHANNELS, other=0.0
            )
            vector_real, vector_imag = _complex_matvec(
                phi_real, phi_imag, ref_real, ref_imag
            )
        else:
            selected_column = cols == reference_index
            vector_real = tl.sum(tl.where(selected_column, phi_real, 0.0), axis=1)
            vector_imag = tl.sum(tl.where(selected_column, phi_imag, 0.0), axis=1)

        if n_iter == 1:
            vector_real, vector_imag = _complex_matvec(
                noise_real, noise_imag, vector_real, vector_imag
            )
        else:
            for _iteration in range(n_iter - 2):
                vector_real, vector_imag = _complex_matvec(
                    phi_real, phi_imag, vector_real, vector_imag
                )
            vector_real, vector_imag = _complex_matvec(
                speech_real, speech_imag, vector_real, vector_imag
            )

        tl.store(output_ptr + vector_offsets, vector_real, channels < CHANNELS)
        tl.store(output_ptr + vector_offsets + 1, vector_imag, channels < CHANNELS)


def rtf_power(
    psd_s: torch.Tensor,
    psd_n: torch.Tensor,
    reference_channel: Union[int, torch.Tensor],
    n_iter: int = 3,
    diagonal_loading: bool = True,
    diag_eps: float = 1e-7,
) -> torch.Tensor:
    """Estimate the steering vector by power iteration.

    The speech and noise PSDs have shape ``(..., freq, channel, channel)``
    and matching complex64 or complex128 dtypes. The result has shape
    ``(..., freq, channel)``. The reference is an index or a tensor of
    channel weights with a shape of ``(..., channel)``.
    """
    if not isinstance(psd_s, torch.Tensor) or not isinstance(psd_n, torch.Tensor):
        raise TypeError("psd_s and psd_n must be torch.Tensor inputs.")
    if psd_s.ndim < 3 or psd_n.ndim < 3:
        raise ValueError("Expected at least 3D PSDs (..., freq, channel, channel).")
    if not psd_s.is_complex() or not psd_n.is_complex():
        raise TypeError("psd_s and psd_n must be complex tensors.")
    if psd_s.shape != psd_n.shape or psd_s.shape[-2] != psd_s.shape[-1]:
        raise ValueError("psd_s and psd_n must have matching shapes and square matrices.")
    if n_iter <= 0:
        raise ValueError("The number of iteration must be greater than 0.")
    if not isinstance(reference_channel, (int, torch.Tensor)):
        raise TypeError("reference_channel must be an int or torch.Tensor.")

    def native():
        return torchaudio.functional.rtf_power(
            psd_s, psd_n, reference_channel, n_iter, diagonal_loading, diag_eps
        )

    channels = psd_s.shape[-1]
    use_reference_tensor = isinstance(reference_channel, torch.Tensor)
    if (
        psd_s.device.type == "cpu"
        or psd_s.device != psd_n.device
        or psd_s.dtype != psd_n.dtype
        or psd_s.dtype not in (torch.complex64, torch.complex128)
        or channels > 16
        or psd_s.numel() == 0
        or not isinstance(n_iter, int)
        or (
            diagonal_loading
            and (not isinstance(diag_eps, (int, float)) or not math.isfinite(diag_eps))
        )
        or psd_s.requires_grad
        or psd_n.requires_grad
        or (use_reference_tensor and reference_channel.requires_grad)
    ):
        return native()

    output_shape = psd_s.shape[:-1]
    reference_index = 0
    if use_reference_tensor:
        if reference_channel.device != psd_s.device or reference_channel.ndim == 0:
            return native()
        # One reference vector is shared by all frequencies in a batch.
        # Unusual references that expand the output are handled natively.
        try:
            reference = reference_channel.expand(output_shape[:-2] + (channels,))
        except RuntimeError:
            return native()
        reference = reference.to(psd_s.dtype).resolve_conj().resolve_neg().contiguous()
        reference_real = torch.view_as_real(reference)
    else:
        if (
            type(reference_channel) is not int
            or not -channels <= reference_channel < channels
        ):
            return native()
        reference_index = reference_channel % channels
        reference_real = None

    with torch_device_fn.device(psd_s.device):
        speech = torch.view_as_real(psd_s.resolve_conj().resolve_neg().contiguous())
        noise = torch.view_as_real(psd_n.resolve_conj().resolve_neg().contiguous())
        output = torch.empty(output_shape, dtype=psd_s.dtype, device=psd_s.device)
        fallback = torch.zeros((), dtype=torch.int32, device=psd_s.device)
        block = triton.next_power_of_2(channels)
        _rtf_power_kernel[(math.prod(output_shape[:-1]),)](
            speech,
            noise,
            reference_real,
            torch.view_as_real(output),
            fallback,
            reference_index,
            psd_s.shape[-3],
            n_iter,
            32.0 * torch.finfo(speech.dtype).eps,
            CHANNELS=channels,
            BLOCK=block,
            DIAGONAL_LOADING=diagonal_loading,
            DIAG_EPS=diag_eps if diagonal_loading else 0.0,
            USE_REFERENCE_TENSOR=use_reference_tensor,
            num_warps=4 if block >= 8 else 1,
        )

    # Match the checked torch.linalg.solve semantics for singular PSDs, and
    # use its solver where a small pivot makes the fused solve less reliable.
    if fallback.item():
        return native()
    return output
