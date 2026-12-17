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

from .accuracy_utils import to_reference


pytestmark = pytest.mark.rtf_power

_DTYPES = [
    torch.complex64,
    pytest.param(
        torch.complex128,
        marks=pytest.mark.skipif(
            not flag_audio.runtime.device.support_fp64,
            reason="The current backend does not support FP64.",
        ),
    ),
]


def _make_psds(shape, dtype, device=flag_audio.device):
    channels = shape[-1]
    generator = torch.Generator().manual_seed(2026)
    speech = torch.randn(shape, dtype=dtype, generator=generator)
    noise = torch.randn(shape, dtype=dtype, generator=generator)
    speech = (speech @ speech.mH) / channels
    noise = (noise @ noise.mH) / channels + 0.5 * torch.eye(channels, dtype=dtype)
    return speech.to(device), noise.to(device)


def _assert_matches_torchaudio(speech, noise, reference_channel, **kwargs):
    output = flag_audio.ops.rtf_power(speech, noise, reference_channel, **kwargs)
    reference = torchaudio.functional.rtf_power(
        to_reference(speech),
        to_reference(noise),
        to_reference(reference_channel)
        if isinstance(reference_channel, torch.Tensor)
        else reference_channel,
        **kwargs,
    )
    assert output.shape == reference.shape
    assert output.dtype == reference.dtype
    assert output.device == speech.device
    if speech.dtype == torch.complex128:
        rtol, atol = 2e-11, 2e-12
    else:
        rtol, atol = 1e-4, 2e-5
    torch.testing.assert_close(
        output.to(reference.device), reference, rtol=rtol, atol=atol
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "shape", [(5, 1, 1), (2, 13, 3, 3), (2, 7, 8, 8), (1, 9, 16, 16)]
)
@pytest.mark.parametrize("n_iter", [1, 2, 3, 5])
def test_rtf_power_integer_reference(shape, dtype, n_iter):
    speech, noise = _make_psds(shape, dtype)
    _assert_matches_torchaudio(speech, noise, -1, n_iter=n_iter)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("batched", [False, True])
def test_rtf_power_tensor_reference(dtype, batched):
    speech, noise = _make_psds((2, 9, 3, 3), dtype)
    if batched:
        reference = torch.tensor(
            [[1, 0, 0], [0, 0, 1]], dtype=torch.int64, device=speech.device
        )
    else:
        reference = torch.tensor([0.0, 1.0, 0.0], device=speech.device)
    _assert_matches_torchaudio(speech, noise, reference, diagonal_loading=False)


def test_rtf_power_complex_reference():
    speech, noise = _make_psds((2, 7, 3, 3), torch.complex64)
    reference = torch.tensor(
        [0.5j, 0.5 + 0.25j, 0.0], dtype=speech.dtype, device=speech.device
    )
    _assert_matches_torchaudio(speech, noise, reference)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_rtf_power_noncontiguous(dtype):
    speech, noise = _make_psds((2, 3, 5, 3, 3), dtype)
    speech = speech.transpose(0, 1).conj()
    noise = noise.transpose(0, 1).conj()
    assert not speech.is_contiguous()
    reference = torch.tensor([1.0, 0.0, 0.0], device=speech.device)
    _assert_matches_torchaudio(speech, noise, reference, diag_eps=0.125)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_rtf_power_complex_row_pivot(dtype):
    speech, _ = _make_psds((3, 2, 2), dtype)
    # The off-diagonal entry is larger than the first diagonal entry, so
    # partial pivoting swaps the two rows despite the matrix being PSD.
    noise = torch.tensor([[1, 2j], [-2j, 8]], dtype=dtype, device=speech.device)
    noise = noise.expand_as(speech)
    _assert_matches_torchaudio(speech, noise, 1, diagonal_loading=False)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_rtf_power_zero_noise(dtype):
    speech = torch.eye(3, dtype=dtype, device=flag_audio.device) * 1e-8
    speech = speech.expand(5, 3, 3)
    noise = torch.zeros_like(speech)
    _assert_matches_torchaudio(speech, noise, 2)


@pytest.mark.skipif(
    not flag_audio.runtime.device.support_fp64,
    reason="The current backend does not support FP64.",
)
def test_rtf_power_extreme_pivot_scale():
    # Both PSDs are equal, so a one-channel solution has unit phi. These
    # pivots exercise both bounds on using a normal FP64 reciprocal.
    psd = torch.tensor([[[1e-310]], [[1e308]]], dtype=torch.complex128)
    matrix = psd.to(flag_audio.device)
    actual = flag_audio.ops.rtf_power(matrix, matrix, 0, diagonal_loading=False)
    torch.testing.assert_close(actual.cpu(), psd[..., 0], rtol=2e-12, atol=0.0)


def test_rtf_power_empty_frequencies():
    speech = torch.empty((2, 0, 3, 3), dtype=torch.complex64, device=flag_audio.device)
    _assert_matches_torchaudio(speech, torch.empty_like(speech), 0)


def test_rtf_power_large_matrix_cpu():
    speech, noise = _make_psds((2, 17, 17), torch.complex64, device="cpu")
    _assert_matches_torchaudio(speech, noise, 0)


def test_rtf_power_singular_noise():
    speech = torch.eye(2, dtype=torch.complex64, device=flag_audio.device).unsqueeze(0)
    with pytest.raises(RuntimeError):
        flag_audio.ops.rtf_power(
            speech, torch.zeros_like(speech), 0, diagonal_loading=False
        )


def test_rtf_power_autograd_cpu():
    speech, noise = _make_psds((3, 2, 2), torch.complex128, device="cpu")
    speech.requires_grad_()
    noise.requires_grad_()
    reference = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    inputs = (speech, noise, reference)
    actual = flag_audio.ops.rtf_power(*inputs)
    expected = torchaudio.functional.rtf_power(*inputs)
    actual_grads = torch.autograd.grad(actual.abs().square().sum(), inputs)
    expected_grads = torch.autograd.grad(expected.abs().square().sum(), inputs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grads, expected_grads)


def test_rtf_power_invalid_inputs():
    speech, noise = _make_psds((7, 2, 2), torch.complex64, device="cpu")
    with pytest.raises(ValueError, match="greater than 0"):
        flag_audio.ops.rtf_power(speech, noise, 0, n_iter=0)
    with pytest.raises(ValueError, match="matching shapes"):
        flag_audio.ops.rtf_power(speech, noise[:1], 0)
    with pytest.raises(TypeError, match="complex tensors"):
        flag_audio.ops.rtf_power(speech, noise.real, 0)
    with pytest.raises(TypeError, match="reference_channel"):
        flag_audio.ops.rtf_power(speech, noise, [0, 1])
    with pytest.raises(IndexError):
        flag_audio.ops.rtf_power(speech, noise, 2)
