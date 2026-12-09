"""MSTFAD 双域编码、融合解码与可编译统一入口。"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

from .decoder import FrequencyAnchoredFusionDecoder
from .freq_ssm import FrequencyDomainEncoder
from .ms_ssm import MultiScaleTemporalEncoder


class MSTFAD(nn.Module):
    """MSTFAD 时频编码与融合重构入口。"""

    def __init__(
        self,
        input_dims: int,
        *,
        d_model: int = 64,
        expand: int = 2,
        d_state: int = 16,
        num_scales: int = 4,
        alpha: float = 2.0,
        alpha_mode: str = "geometric",
        scale_input: str = "shared",
        conv_kernel: int = 4,
        n_heads: int = 4,
        scan_impl: str = "chunked",
        chunk_size: int = 20,
        grad_checkpoint: bool = True,
        use_d_skip: bool = False,
        dropout: float = 0.0,
        use_frequency: bool = True,
        wavelet: str = "db4",
        wavelet_level: int = 3,
        wavelet_mode: str = "zero",
        delta_fp32: bool = False,
    ) -> None:
        super().__init__()
        self.temporal_encoder = MultiScaleTemporalEncoder(
            input_dims=input_dims,
            d_model=d_model,
            expand=expand,
            d_state=d_state,
            num_scales=num_scales,
            alpha=alpha,
            alpha_mode=alpha_mode,
            scale_input=scale_input,
            conv_kernel=conv_kernel,
            scan_impl=scan_impl,
            chunk_size=chunk_size,
            grad_checkpoint=grad_checkpoint,
            use_d_skip=use_d_skip,
            delta_fp32=delta_fp32,
        )
        self.decoder = FrequencyAnchoredFusionDecoder(
            d_inner=self.temporal_encoder.d_inner,
            output_dims=input_dims,
            num_scales=num_scales,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.use_frequency = use_frequency
        self.frequency_encoder = (
            FrequencyDomainEncoder(
                input_dims=input_dims,
                d_model=d_model,
                expand=expand,
                d_state=d_state,
                conv_kernel=conv_kernel,
                wavelet=wavelet,
                level=wavelet_level,
                mode=wavelet_mode,
                scan_impl=scan_impl,
                chunk_size=chunk_size,
                grad_checkpoint=grad_checkpoint,
            )
            if use_frequency
            else None
        )
        # No parameters, buffers or RNG consumption in the legacy rec path.
        self.deta_predictor: nn.Module | None = None
        self.deta_calibrator: nn.Module | None = None

    @property
    def anchor_source(self) -> str:
        """返回当前解码 query 的来源，便于消融与日志明确区分。"""

        return "frequency" if self.use_frequency else "temporal"

    def encode(self, x: Tensor) -> tuple[Tensor, list[Tensor], Tensor | None]:
        """只运行双域编码器；MINE 预训练时可跳过无用的 decoder。"""

        x_hat, scale_features = self.temporal_encoder(x)
        frequency_features = (
            self.frequency_encoder(x)
            if self.frequency_encoder is not None
            else None
        )
        return x_hat, scale_features, frequency_features

    def forward_features(
        self,
        x: Tensor,
    ) -> tuple[Tensor, Tensor, list[Tensor], Tensor | None]:
        x_hat, scale_features, frequency_features = self.encode(x)

        if frequency_features is not None:
            anchor = frequency_features
        else:
            # 保留 w/o Freq 消融：没有频域表示时，以最后时域尺度作 query。
            anchor = scale_features[-1]
        reconstruction = self.decoder(anchor, scale_features)
        return reconstruction, x_hat, scale_features, frequency_features

    def forward(
        self,
        x: Tensor,
        *,
        output: Literal["reconstruction", "encoding", "features", "deta_inputs", "diagnostics", "scores"] = "reconstruction",
    ) -> Tensor | tuple[Tensor, list[Tensor], Tensor | None] | tuple[
        Tensor,
        Tensor,
        list[Tensor],
        Tensor | None,
    ] | dict[str, Tensor]:
        """统一所有计算入口，使可选 ``torch.compile`` 覆盖训练主路径。

        ``torch.compile(nn.Module)`` 只包装 ``__call__/forward``，直接调用
        ``encode`` 或 ``forward_features`` 会绕开编译。三个静态输出模式会由
        Dynamo 分别专门化；默认模式仍保持原来的纯重构接口。
        """

        if output == "encoding":
            return self.encode(x)
        if output == "features":
            return self.forward_features(x)
        if output == "reconstruction":
            reconstruction, _, _, _ = self.forward_features(x)
            return reconstruction
        if output == "deta_inputs":
            features = self.temporal_encoder.input_encoder(x)
            logits, delta = self.temporal_encoder.delta_details(features)
            return {"features": features, "logits": logits, "delta": delta}
        if output == "scores":
            if self.deta_predictor is None or self.deta_calibrator is None:
                raise RuntimeError("rec+deta scoring requires a fitted checkpoint")
            # A restored detector uses the same precision policy as calibration.
            with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                    enabled=x.device.type == "cuda" and self.deta_calibrator.amp_dtype == "bf16"):
                diagnostic = self.forward(x, output="diagnostics")
            result = self.deta_calibrator(diagnostic["reconstruction"].float() - x.float(), diagnostic["deta"])
            result["score_mask"] = (
                torch.arange(x.shape[1], device=x.device)[None, :] >= self.deta_calibrator.context
            ).expand(x.shape[0], -1)
            return result
        if output == "diagnostics":
            if self.temporal_encoder.scale_input != "shared":
                raise ValueError("deta diagnostics require scale_input=shared")
            reconstruction, features, _, _ = self.forward_features(x)
            logits, delta = self.temporal_encoder.delta_details(features)
            result = {"reconstruction": reconstruction, "features": features,
                      "logits": logits, "delta": delta}
            if self.deta_predictor is not None:
                result["deta"] = self.deta_predictor(features, logits, delta)
            return result
        raise ValueError(f"未知 output 模式: {output}")
