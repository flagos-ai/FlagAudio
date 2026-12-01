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
from flag_audio.ops import contrast

from .accuracy_utils import (
    FLOAT_DTYPES,
    gems_assert_close,
    to_reference,
)


# ---------------------------------------------------------------------------
# 通用功能/数值测试（标准第 9.1 节第 1、2 项）
# ---------------------------------------------------------------------------
@pytest.mark.contrast
@pytest.mark.parametrize("shape", [(3,), (2, 4), (3, 2, 5), (16, 7, 57, 32)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("enhancement_amount", [0.0, 50.0, 75.0, 100.0])
def test_accuracy_contrast(shape, dtype, enhancement_amount):
    waveform = torch.randn(shape, dtype=dtype, device=flag_audio.device)
    ref_waveform = to_reference(waveform, True)

    ref_out = torchaudio.functional.contrast(ref_waveform, enhancement_amount)
    res_out = contrast(waveform, enhancement_amount)

    gems_assert_close(res_out, ref_out, dtype)


# ---------------------------------------------------------------------------
# 边界与健壮性测试（标准第 9.1 节第 5 项）
# ---------------------------------------------------------------------------
@pytest.mark.contrast
def test_contrast_empty_tensor():
    """空 tensor 应返回空 tensor，不报错。"""
    x = torch.empty((0, 10), dtype=torch.float32, device=flag_audio.device)
    out = contrast(x)
    assert out.shape == x.shape
    assert out.numel() == 0


@pytest.mark.contrast
def test_contrast_zero_dim():
    """0 维 tensor 也应正确处理。"""
    x = torch.tensor(0.5, dtype=torch.float32, device=flag_audio.device)
    out = contrast(x)
    ref = torchaudio.functional.contrast(x)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.contrast
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_contrast_dtype_preserved(dtype):
    """输出 dtype 应与输入一致。"""
    x = torch.randn((4, 8), dtype=dtype, device=flag_audio.device)
    out = contrast(x)
    assert out.dtype == dtype


@pytest.mark.contrast
def test_contrast_non_contiguous():
    """非连续输入应正确处理（通过 reshape 展平后 kernel 看到的是连续视图）。"""
    # 转置产生非连续布局
    x = torch.randn((8, 4), dtype=torch.float32, device=flag_audio.device).t()
    assert not x.is_contiguous()
    out = contrast(x)
    ref = torchaudio.functional.contrast(x)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.contrast
def test_contrast_large_tensor():
    """大 tensor 验证 grid/边界正确。"""
    n = 1_000_003  # 不是 BLOCK_SIZE 的整数倍
    x = torch.randn(n, dtype=torch.float32, device=flag_audio.device)
    out = contrast(x)
    ref = torchaudio.functional.contrast(x)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 异常输入测试（标准第 3.2 节输入检查）
# ---------------------------------------------------------------------------
@pytest.mark.contrast
@pytest.mark.parametrize("bad_amount", [-0.1, 100.1, -1.0, 200.0])
def test_contrast_invalid_amount(bad_amount):
    """enhancement_amount 超出 [0, 100] 应抛 ValueError。"""
    x = torch.randn((4,), dtype=torch.float32, device=flag_audio.device)
    with pytest.raises(ValueError):
        contrast(x, bad_amount)


@pytest.mark.contrast
def test_contrast_non_tensor_input():
    """非 tensor 输入应抛 TypeError。"""
    with pytest.raises(TypeError):
        contrast([0.1, 0.2, 0.3])
