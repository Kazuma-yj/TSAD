"""频域锚定的多尺度注意力融合解码器（M2 先使用时域临时锚点）。"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FrequencyAnchoredFusionDecoder(nn.Module):
    """使用 SDPA 将一个全局锚点与各时域尺度逐一做多头交叉注意力。"""

    def __init__(
        self,
        *,
        d_inner: int,
        output_dims: int,
        num_scales: int,
        n_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_inner <= 0 or output_dims <= 0 or num_scales <= 0:
            raise ValueError("d_inner、output_dims、num_scales 必须为正整数")
        if n_heads <= 0 or d_inner % n_heads != 0:
            raise ValueError("n_heads 必须为正数且整除 d_inner")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout 必须位于 [0,1)")

        self.d_inner = d_inner
        self.output_dims = output_dims
        self.num_scales = num_scales
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads
        self.dropout = dropout

        self.query_projection = nn.Linear(d_inner, d_inner)
        self.key_projections = nn.ModuleList(
            nn.Linear(d_inner, d_inner) for _ in range(num_scales)
        )
        self.value_projections = nn.ModuleList(
            nn.Linear(d_inner, d_inner) for _ in range(num_scales)
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(d_inner, 2 * d_inner),
            nn.GELU(),
            nn.Linear(2 * d_inner, d_inner),
        )
        self.layer_norm = nn.LayerNorm(d_inner)

        # 论文 Eq.14 没有把 d_inner 映射回原始维度；按 SPEC 裁定 #11 补齐。
        self.output_projection = nn.Linear(d_inner, output_dims)

    def _split_heads(self, tensor: Tensor) -> Tensor:
        batch, length, _ = tensor.shape
        return tensor.reshape(
            batch, length, self.n_heads, self.head_dim
        ).transpose(1, 2)

    def _merge_heads(self, tensor: Tensor) -> Tensor:
        batch, _, length, _ = tensor.shape
        return tensor.transpose(1, 2).contiguous().reshape(
            batch, length, self.d_inner
        )

    def forward(self, anchor: Tensor, scale_features: list[Tensor]) -> Tensor:
        if anchor.ndim != 3 or anchor.shape[-1] != self.d_inner:
            raise ValueError(
                f"anchor 应为 (B,L,{self.d_inner})，实际为 {tuple(anchor.shape)}"
            )
        if len(scale_features) != self.num_scales:
            raise ValueError(
                f"需要 {self.num_scales} 个尺度，实际得到 {len(scale_features)}"
            )

        query = self._split_heads(self.query_projection(anchor))
        fused: Tensor | None = None
        attention_dropout = self.dropout if self.training else 0.0

        for scale_index, features in enumerate(scale_features):
            if features.shape != anchor.shape:
                raise ValueError(
                    f"第 {scale_index + 1} 尺度形状 {tuple(features.shape)} "
                    f"与 anchor {tuple(anchor.shape)} 不一致"
                )
            key = self._split_heads(self.key_projections[scale_index](features))
            value = self._split_heads(self.value_projections[scale_index](features))

            # PyTorch 2.5 会在可用时自动选择 flash/mem-efficient SDPA 后端。
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=attention_dropout,
                is_causal=False,
            )
            attended = self._merge_heads(attended)
            fused = attended if fused is None else fused + attended

        assert fused is not None  # num_scales 在构造时已保证大于 0
        decoded = self.layer_norm(fused + self.feed_forward(fused))
        return self.output_projection(decoded)
