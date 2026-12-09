"""MSTFAD 频域编码器：DWT、共享 SSM、IDWT 与门控融合（SPEC 4.3）。"""

from __future__ import annotations

import math
from collections.abc import Sequence

import ptwt
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .ms_ssm import ScaleSSMBlock, TemporalInputEncoder


def wavelet_decompose(
    x: Tensor,
    *,
    wavelet: str = "db4",
    level: int = 3,
    mode: str = "zero",
) -> list[Tensor]:
    """沿最后一维做标准 ptwt 多层一维小波分解。

    ptwt 的返回顺序是 ``[cA_K, cD_K, ..., cD_1]``。这里不改写其
    长度规则，避免复现论文 Eq.9 中互相矛盾的手工下标公式。
    """

    if x.ndim < 1:
        raise ValueError("小波输入至少需要一个维度")
    if level <= 0:
        raise ValueError("level 必须为正整数")
    return list(ptwt.wavedec(x, wavelet, level=level, mode=mode, axis=-1))


def wavelet_reconstruct(
    coefficients: Sequence[Tensor],
    *,
    wavelet: str = "db4",
    target_length: int,
) -> Tensor:
    """用同一个 ptwt 库做逆变换，并裁回原始序列长度。"""

    if len(coefficients) < 2:
        raise ValueError("至少需要低频与一个高频系数")
    if target_length <= 0:
        raise ValueError("target_length 必须为正整数")
    reconstructed = ptwt.waverec(list(coefficients), wavelet, axis=-1)
    if reconstructed.shape[-1] < target_length:
        raise ValueError(
            f"IDWT 输出长度 {reconstructed.shape[-1]} 小于目标 {target_length}"
        )
    return reconstructed[..., :target_length]


def pad_subbands_to_batch(
    coefficients: Sequence[Tensor],
) -> tuple[Tensor, Tensor, list[int]]:
    """把不同长度的子带补到同长，再沿 batch 维拼接。

    输入中每个系数形状为 ``(B, C, L_k)``；输出 padded 为
    ``(B*num_bands, max(L_k), C)``，mask 为 ``(..., max_len, 1)``。
    """

    if not coefficients:
        raise ValueError("coefficients 不能为空")
    first = coefficients[0]
    if first.ndim != 3:
        raise ValueError("每个子带必须是 (B,C,L_k)")
    batch, channels = first.shape[:2]
    lengths = [coefficient.shape[-1] for coefficient in coefficients]
    max_length = max(lengths)
    padded_bands: list[Tensor] = []
    masks: list[Tensor] = []

    for band_index, (coefficient, band_length) in enumerate(
        zip(coefficients, lengths, strict=True)
    ):
        if coefficient.ndim != 3 or coefficient.shape[:2] != (batch, channels):
            raise ValueError(
                f"第 {band_index + 1} 个子带 batch/channel 形状不一致"
            )
        sequence = coefficient.transpose(1, 2)  # (B, L_k, C)
        padded_bands.append(F.pad(sequence, (0, 0, 0, max_length - band_length)))
        valid = torch.arange(max_length, device=coefficient.device) < band_length
        masks.append(valid.view(1, max_length, 1).expand(batch, -1, -1))

    return (
        torch.cat(padded_bands, dim=0),
        torch.cat(masks, dim=0),
        lengths,
    )


def _unpad_batch_to_subbands(
    padded: Tensor,
    *,
    batch_size: int,
    lengths: Sequence[int],
) -> list[Tensor]:
    """撤销 batch 拼接与末尾补齐，恢复 ptwt 需要的系数列表。"""

    if padded.shape[0] != batch_size * len(lengths):
        raise ValueError("padded batch 大小与子带数不匹配")
    bands = padded.split(batch_size, dim=0)
    return [
        band[:, :band_length].transpose(1, 2)
        for band, band_length in zip(bands, lengths, strict=True)
    ]


class FrequencyDomainEncoder(nn.Module):
    """独立频域输入编码 + 共享子带 SSM + IDWT 门控输出。"""

    def __init__(
        self,
        input_dims: int,
        *,
        d_model: int = 64,
        expand: int = 2,
        d_state: int = 16,
        conv_kernel: int = 4,
        wavelet: str = "db4",
        level: int = 3,
        mode: str = "zero",
        scan_impl: str = "chunked",
        chunk_size: int = 20,
        grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        if d_model <= 0 or expand <= 0 or d_state <= 0:
            raise ValueError("d_model、expand、d_state 必须为正整数")
        if level <= 0:
            raise ValueError("小波 level 必须为正整数")

        self.input_dims = input_dims
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.wavelet = wavelet
        self.level = level
        self.mode = mode
        self.grad_checkpoint = grad_checkpoint

        # 与时域分支同构但参数完全独立的输入编码器。
        self.input_encoder = TemporalInputEncoder(
            input_dims=input_dims,
            d_inner=self.d_inner,
            conv_kernel=conv_kernel,
        )
        self.gate_projection = nn.Linear(input_dims, self.d_inner)

        # 所有 K+1 个子带共享以下一套 SSM 参数，但不与时域分支共享。
        initial_a_log = torch.arange(1, d_state + 1, dtype=torch.float32).log()
        self.a_log = nn.Parameter(initial_a_log.repeat(self.d_inner, 1))
        self.dt_rank = math.ceil(d_model / 16)
        self.delta_projection_in = nn.Linear(self.d_inner, self.dt_rank)
        self.delta_projection_out = nn.Linear(self.dt_rank, self.d_inner)
        self.shared_ssm = ScaleSSMBlock(
            self.d_inner,
            d_state,
            scan_impl=scan_impl,
            chunk_size=chunk_size,
            use_d_skip=False,
        )
        self.output_projection = nn.Linear(self.d_inner, self.d_inner)

    def _base_delta(self, features: Tensor) -> Tensor:
        return F.softplus(
            self.delta_projection_out(self.delta_projection_in(features))
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_dims:
            raise ValueError(
                f"x 应为 (B,L,{self.input_dims})，实际为 {tuple(x.shape)}"
            )
        batch, original_length, _ = x.shape
        gate = F.silu(self.gate_projection(x))
        frequency_input = self.input_encoder(x)

        # ptwt 的卷积滤波和逆变换统一使用 fp32，避免 bf16 边界填充误差；
        # cast 操作仍保留梯度，因此频域输入编码器可以正常训练。
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            coefficients = wavelet_decompose(
                frequency_input.transpose(1, 2).float(),
                wavelet=self.wavelet,
                level=self.level,
                mode=self.mode,
            )
        padded, mask, lengths = pad_subbands_to_batch(coefficients)
        mask_value = mask.to(dtype=padded.dtype)

        # padding 处令输入和 Δ 都为零：A_bar=1、B_bar*x=0，状态保持不变。
        # 共享块的输出 Linear 含 bias，因此块输出后仍需再次乘 mask。
        padded = padded * mask_value
        delta = self._base_delta(padded) * mask_value
        a = -torch.exp(self.a_log)
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            processed = checkpoint(
                self.shared_ssm,
                padded,
                delta,
                a,
                use_reentrant=False,
            )
        else:
            processed = self.shared_ssm(padded, delta, a)
        processed = processed * mask_value

        processed_coefficients = _unpad_batch_to_subbands(
            processed,
            batch_size=batch,
            lengths=lengths,
        )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            reconstructed = wavelet_reconstruct(
                [coefficient.float() for coefficient in processed_coefficients],
                wavelet=self.wavelet,
                target_length=original_length,
            )

        reconstructed = reconstructed.transpose(1, 2)  # (B, L, d_inner)
        return self.output_projection(reconstructed * gate)
