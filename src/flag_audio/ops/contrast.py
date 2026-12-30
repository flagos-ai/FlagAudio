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

"""contrast 算子：对标 torchaudio.functional.contrast。

算法（与 torchaudio 一致）：
    contrast_factor = enhancement_amount / 750.0
    temp1 = waveform * (pi / 2)
    temp2 = contrast_factor * sin(temp1 * 4)
    output = sin(temp1 + temp2)

本实现遵循 flaggems_triton_operator_development_standard.md：
  - 设备来自输入，kernel launch 位于 torch_device_fn.device 上下文
  - 通用路径不绑定 vendor
  - fp32 中间精度，store 转回输出 dtype
  - kernel / wrapper 分离
  - 明确的输入校验
"""

# 

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _contrast_kernel(
    input_ptr,
    output_ptr,
    contrast_factor,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """逐元素计算 contrast。

    Args:
        input_ptr: 输入 tensor（已展平为 1D 视图）
        output_ptr: 输出 tensor
        contrast_factor: enhancement_amount / 750.0（host 端计算）
        n_elements: 元素总数（运行时参数）
        BLOCK_SIZE: 每 program 处理元素数（编译期常量）
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # load 后提升到 fp32，保证三角函数和乘法的中间精度
    x = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    # temp1 = x * (pi / 2)
    half_pi = 1.5707963267948966
    temp1 = x * half_pi
    # temp2 = contrast_factor * sin(temp1 * 4)
    temp2 = contrast_factor * tl.sin(temp1 * 4.0)
    # output = sin(temp1 + temp2)
    y = tl.sin(temp1 + temp2)

    # store 前转回输出元素类型
    tl.store(output_ptr + offsets, y.to(output_ptr.dtype.element_ty), mask=mask)


def contrast(waveform: torch.Tensor, enhancement_amount: float = 75.0) -> torch.Tensor:
    """Apply contrast effect.

    Args:
        waveform: Input waveform of shape (..., time).
        enhancement_amount: Contrast enhancement amount, range [0, 100].

    Returns:
        Waveform of the same shape, device and dtype as input.
    """
    # ---- 输入校验（标准第 3.2 节）----
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("waveform must be a torch.Tensor")
    if not 0.0 <= enhancement_amount <= 100.0:
        raise ValueError(
            f"enhancement_amount must be in [0, 100], got {enhancement_amount}"
        )

    # 设备来自输入（标准第 4.1 节）
    device = waveform.device

    # 空 tensor 直接返回（标准第 3.1 节边界处理）
    # 用 contiguous_format 保证输出连续，这样 reshape(-1) 是视图而非拷贝，
    # kernel 写入能正确反映到 out 上。
    out = torch.empty_like(waveform, memory_format=torch.contiguous_format)
    n_elements = waveform.numel()
    if n_elements == 0:
        return out

    # 展平为 1D 视图处理（out 是连续的，所以 reshape 是视图；
    # waveform 若非连续，reshape 会拷贝为连续，这是正确的）
    waveform_flat = waveform.reshape(-1)
    out_flat = out.reshape(-1)

    # host 端计算标量，避免每个 program 重复计算
    contrast_factor = enhancement_amount / 750.0

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    # kernel launch 位于正确的 device context（标准第 4.1 节）
    with torch_device_fn.device(device):
        _contrast_kernel[grid](
            waveform_flat,
            out_flat,
            contrast_factor,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

    return out


def test_op():
    """文件内自测（标准第 9 节）。"""
    import torchaudio

    device = "cuda"
    waveform = torch.tensor(
        [[0.0, 0.1, 0.5, 1.0, -0.3, -1.0], [0.2, -0.7, 0.9, 0.0, 0.3, -0.5]],
        dtype=torch.float32,
        device=device,
    )

    for amount in [0.0, 50.0, 75.0, 100.0]:
        out = contrast(waveform, amount)
        ref = torchaudio.functional.contrast(waveform, amount)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)

    print("contrast 自测通过")


if __name__ == "__main__":
    test_op()
