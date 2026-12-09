"""MSTFAD 多尺度时域编码器（SPEC 4.1、4.2）。"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .ssm import selective_scan_chunked, selective_scan_ref


ScanImplementation = Literal["ref", "chunked"]
AlphaMode = Literal["geometric", "linear"]
ScaleInputMode = Literal["shared", "cascaded"]


class TemporalInputEncoder(nn.Module):
    """公式 (1) 的线性投影与因果深度卷积。"""

    def __init__(self, input_dims: int, d_inner: int, conv_kernel: int = 4) -> None:
        super().__init__()
        if input_dims <= 0 or d_inner <= 0:
            raise ValueError("input_dims 和 d_inner 必须为正整数")
        if conv_kernel <= 0:
            raise ValueError("conv_kernel 必须为正整数")

        self.input_dims = input_dims
        self.d_inner = d_inner
        self.conv_kernel = conv_kernel
        self.input_projection = nn.Linear(input_dims, d_inner)

        # padding=k-1 后输出长度是 L+k-1；再裁掉末尾 k-1 个位置，
        # 使第 t 个输出只依赖 x[:t+1]，不会看到未来。
        self.depthwise_conv = nn.Conv1d(
            d_inner,
            d_inner,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=d_inner,
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_dims:
            raise ValueError(
                f"x 应为 (B,L,{self.input_dims})，实际为 {tuple(x.shape)}"
            )

        projected = self.input_projection(x)  # (B, L, d_inner)
        convolved = self.depthwise_conv(projected.transpose(1, 2))
        if self.conv_kernel > 1:
            convolved = convolved[..., : -(self.conv_kernel - 1)]
        return F.silu(convolved.transpose(1, 2))


class ScaleSSMBlock(nn.Module):
    """单个尺度的输入相关 B/C 投影、选择性扫描与输出投影。"""

    def __init__(
        self,
        d_inner: int,
        d_state: int,
        *,
        scan_impl: ScanImplementation,
        chunk_size: int,
        use_d_skip: bool,
    ) -> None:
        super().__init__()
        if scan_impl not in ("ref", "chunked"):
            raise ValueError(f"未知 scan_impl: {scan_impl}")

        self.d_inner = d_inner
        self.d_state = d_state
        self.scan_impl = scan_impl
        self.chunk_size = chunk_size
        self.b_projection = nn.Linear(d_inner, d_state)
        self.c_projection = nn.Linear(d_inner, d_state)
        self.output_projection = nn.Linear(d_inner, d_inner)

        # 论文公式没有 Mamba 的 D 跳连，默认关闭；仅为规范要求的消融开关保留。
        if use_d_skip:
            self.d_skip = nn.Parameter(torch.ones(d_inner))
        else:
            self.register_parameter("d_skip", None)

    def forward(self, x: Tensor, delta: Tensor, a: Tensor) -> Tensor:
        b = self.b_projection(x)  # (B, L, N)
        c = self.c_projection(x)  # (B, L, N)

        # exp/状态递推在 bf16 中容易积累误差。无论外层是否开启 AMP，
        # 扫描本体都退出 autocast 并使用 fp32；线性层仍可享受 bf16 省显存。
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scan_args = (
                x.float(),
                delta.float(),
                a.float(),
                b.float(),
                c.float(),
            )
            if self.scan_impl == "ref":
                scanned = selective_scan_ref(*scan_args)
            else:
                scanned = selective_scan_chunked(
                    *scan_args,
                    chunk_size=self.chunk_size,
                )

        # 扫描结果为 fp32；回到外层 dtype 后再进入可 autocast 的线性投影。
        scanned = scanned.to(dtype=x.dtype)
        if self.d_skip is not None:
            scanned = scanned + x * self.d_skip
        return self.output_projection(scanned)


def _scale_factors(
    num_scales: int,
    alpha: float,
    mode: AlphaMode,
) -> Tensor:
    if num_scales <= 0:
        raise ValueError("num_scales 必须为正整数")
    if alpha < 1.0:
        raise ValueError("alpha 必须 >= 1")
    indices = torch.arange(num_scales, dtype=torch.float32)
    if mode == "geometric":
        # 代码下标 0 对应论文 s=1，因此第一尺度不缩放。
        return torch.pow(torch.tensor(alpha, dtype=torch.float32), indices)
    if mode == "linear":
        # 让第二尺度仍等于 alpha，便于与几何模式做同尺度消融。
        return 1.0 + indices * (alpha - 1.0)
    raise ValueError(f"未知 alpha_mode: {mode}")


class MultiScaleTemporalEncoder(nn.Module):
    """共享 A/Δ、尺度独立 B/C 的 coarse-to-fine 时域编码器。"""

    def __init__(
        self,
        input_dims: int,
        *,
        d_model: int = 64,
        expand: int = 2,
        d_state: int = 16,
        num_scales: int = 4,
        alpha: float = 2.0,
        alpha_mode: AlphaMode = "geometric",
        scale_input: ScaleInputMode = "shared",
        conv_kernel: int = 4,
        scan_impl: ScanImplementation = "chunked",
        chunk_size: int = 20,
        grad_checkpoint: bool = True,
        use_d_skip: bool = False,
        delta_fp32: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or expand <= 0 or d_state <= 0:
            raise ValueError("d_model、expand、d_state 必须为正整数")
        if scale_input not in ("shared", "cascaded"):
            raise ValueError(f"未知 scale_input: {scale_input}")

        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.num_scales = num_scales
        self.scale_input = scale_input
        self.grad_checkpoint = grad_checkpoint
        self.delta_fp32 = delta_fp32

        self.input_encoder = TemporalInputEncoder(
            input_dims=input_dims,
            d_inner=self.d_inner,
            conv_kernel=conv_kernel,
        )

        # S4D-real 初始化：A[:, n] = -(n+1)。保存 log(-A) 可保证训练中 A 始终为负。
        initial_a_log = torch.arange(1, d_state + 1, dtype=torch.float32).log()
        self.a_log = nn.Parameter(initial_a_log.repeat(self.d_inner, 1))

        # W_Δ 在所有尺度间共享；低秩维度按 ceil(d_model/16) 计算。
        self.dt_rank = math.ceil(d_model / 16)
        self.delta_projection_in = nn.Linear(self.d_inner, self.dt_rank)
        self.delta_projection_out = nn.Linear(self.dt_rank, self.d_inner)

        self.scale_blocks = nn.ModuleList(
            [
                ScaleSSMBlock(
                    self.d_inner,
                    d_state,
                    scan_impl=scan_impl,
                    chunk_size=chunk_size,
                    use_d_skip=use_d_skip,
                )
                for _ in range(num_scales)
            ]
        )
        self.register_buffer(
            "scale_factors",
            _scale_factors(num_scales, alpha, alpha_mode),
            persistent=True,
        )

    def _base_delta(self, features: Tensor) -> Tensor:
        if self.delta_fp32:
            return self.delta_details(features)[1]
        return F.softplus(
            self.delta_projection_out(self.delta_projection_in(features))
        )

    def delta_details(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Explicit diagnostics; rec+deta uses this same fp32 generator in scans."""
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            logits = self.delta_projection_out(self.delta_projection_in(features.float()))
            return logits, F.softplus(logits)

    def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        x_hat = self.input_encoder(x)  # 裁定 #3：X^(0) = X_hat
        a = -torch.exp(self.a_log)
        scale_outputs: list[Tensor] = []
        residual = x_hat

        # 默认 shared 模式只计算一次 Δ_base，所有尺度读取同一个 X_hat。
        shared_delta = self._base_delta(x_hat) if self.scale_input == "shared" else None

        for scale_index, block in enumerate(self.scale_blocks):
            scan_input = x_hat if self.scale_input == "shared" else residual
            base_delta = (
                shared_delta
                if shared_delta is not None
                else self._base_delta(scan_input)
            )
            scaled_delta = base_delta * self.scale_factors[scale_index]

            # 逐尺度 checkpoint 是 4GB 显存约束下的硬要求。
            # use_reentrant=False 同时满足 PyTorch 2.5 的推荐调用方式。
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                update = checkpoint(
                    block,
                    scan_input,
                    scaled_delta,
                    a,
                    use_reentrant=False,
                )
            else:
                update = block(scan_input, scaled_delta, a)

            # 只在输出侧残差累加；默认并不把上一尺度作为下一尺度 SSM 输入。
            residual = residual + update
            scale_outputs.append(residual)

        return x_hat, scale_outputs
