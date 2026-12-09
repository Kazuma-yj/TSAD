"""MINE critic、局部互信息和多尺度 ICC（SPEC 4.4）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn


MIEstimator = Literal["dv", "infonce"]


@dataclass(frozen=True)
class CriticEstimate:
    """单尺度 MI 与逐点贡献；DV 的逐点贡献共享一个全局归一化常数。"""

    local_mi: Tensor  # (B, L)
    mi: Tensor  # scalar
    joint_scores: Tensor | None = None  # (B, L), detached DV evaluation statistics
    marginal_exp: Tensor | None = None  # (B, L), mean over negatives only


@dataclass(frozen=True)
class EnsembleEstimate:
    """所有尺度的 ICC 输出。"""

    local_mi: Tensor  # (S, B, L)
    per_scale_mi: Tensor  # (S,)
    info_loss: Tensor  # -(1/S) * sum_s I_s
    joint_scores: Tensor | None = None  # (S, B, L)
    marginal_exp: Tensor | None = None  # (S, B, L)


def _non_identity_permutation(
    size: int,
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    """生成置乱；若随机结果碰巧是恒等排列，则循环平移一位。"""

    indices = torch.arange(size, device=device)
    if size <= 1:
        return indices
    permutation = torch.randperm(size, device=device, generator=generator)
    if torch.equal(permutation, indices):
        permutation = permutation.roll(1)
    return permutation


def _shuffle_anchor_in_batch(
    anchor: Tensor,
    *,
    generator: torch.Generator | None,
) -> Tensor:
    """Shuffle only the sample axis while preserving time alignment and gradients."""

    if anchor.ndim != 3:
        raise ValueError("anchor 必须是 (B,L,D)")
    permutation = _non_identity_permutation(
        anchor.shape[0],
        device=anchor.device,
        generator=generator,
    )
    return anchor[permutation]


class MINECritic(nn.Module):
    """一个尺度对应一个独立的 MINE critic。"""

    def __init__(
        self,
        feature_dim: int,
        *,
        hidden_dim: int = 256,
        num_negatives: int = 8,
        estimator: MIEstimator = "dv",
        ema_decay: float = 0.99,
        clamp_value: float = 10.0,
    ) -> None:
        super().__init__()
        if feature_dim <= 0 or hidden_dim <= 0:
            raise ValueError("feature_dim 和 hidden_dim 必须为正整数")
        if num_negatives <= 0:
            raise ValueError("num_negatives 必须为正整数")
        if estimator not in ("dv", "infonce"):
            raise ValueError(f"未知 MI estimator: {estimator}")
        if not 0.0 < ema_decay < 1.0:
            raise ValueError("ema_decay 必须位于 (0,1)")

        self.feature_dim = feature_dim
        self.num_negatives = num_negatives
        self.estimator = estimator
        self.ema_decay = ema_decay
        self.clamp_value = clamp_value
        self.network = nn.Sequential(
            nn.Linear(2 * feature_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

        # EMA 只修正 DV 分母的梯度，不作为可训练参数或 checkpoint 判据。
        self.register_buffer("ema_exp_marginal", torch.tensor(1.0))
        self.register_buffer("ema_initialized", torch.tensor(False))

    def score(self, first: Tensor, second: Tensor) -> Tensor:
        if first.shape != second.shape:
            raise ValueError("critic 的两个输入必须同形")
        if first.ndim < 2 or first.shape[-1] != self.feature_dim:
            raise ValueError(
                f"critic 输入最后一维必须为 {self.feature_dim}，实际 {tuple(first.shape)}"
            )
        score = self.network(torch.cat((first, second), dim=-1)).squeeze(-1)
        return score.clamp(-self.clamp_value, self.clamp_value)

    def _negative_scores(
        self,
        first: Tensor,
        second: Tensor,
        *,
        num_negatives: int,
        generator: torch.Generator | None,
    ) -> Tensor:
        batch, length, _ = first.shape
        if batch <= 1 and length <= 1:
            raise ValueError("batch 和 time 不能同时为 1，否则无法构造负样本")

        shuffled_anchors: list[Tensor] = []
        for _ in range(num_negatives):
            batch_permutation = _non_identity_permutation(
                batch,
                device=second.device,
                generator=generator,
            )
            time_permutation = _non_identity_permutation(
                length,
                device=second.device,
                generator=generator,
            )
            # 两个轴分别置乱，避免“生成了索引但没有真正应用”的常见错误。
            shuffled_anchors.append(second[batch_permutation][:, time_permutation])

        shuffled = torch.stack(shuffled_anchors, dim=0)  # (M, B, L, D)
        expanded_first = first.unsqueeze(0).expand(num_negatives, -1, -1, -1)
        return self.score(expanded_first, shuffled)  # (M, B, L)

    def _negative_scores_from_bank(
        self,
        first: Tensor,
        negative_anchor_bank: Tensor,
        *,
        num_negatives: int,
        point_offset: int,
        negative_anchor_source_ids: Tensor | None,
        source_point_offset: int | None,
    ) -> Tensor:
        """Use deterministic normal anchors independent of evaluation batches.

        Each global point index receives ``num_negatives`` evenly separated bank
        entries. As point indices advance, the selection rotates through the
        complete bank. Consequently changing a DataLoader batch boundary does
        not change any point's negative anchors. Optional source IDs exclude an
        evaluation point's own positive anchor without comparing float values.
        """

        if point_offset < 0:
            raise ValueError("point_offset 不能为负")
        if negative_anchor_bank.ndim != 2:
            raise ValueError("negative_anchor_bank 必须是 (K,D)")
        bank_size, feature_dim = negative_anchor_bank.shape
        if feature_dim != self.feature_dim:
            raise ValueError(
                "negative_anchor_bank 特征维不匹配："
                f"需要 {self.feature_dim}，实际 {feature_dim}"
            )
        if bank_size <= 0:
            raise ValueError("negative_anchor_bank 不能为空")
        if not 0 < num_negatives <= bank_size:
            raise ValueError("bank 推理负样本数必须位于 [1, bank_size]")

        batch, length, _ = first.shape
        point_count = batch * length
        bank = negative_anchor_bank.to(device=first.device, dtype=first.dtype)
        global_points = torch.arange(
            point_offset,
            point_offset + point_count,
            device=first.device,
        )
        bank_stride = max(1, bank_size // num_negatives)
        negative_offsets = (
            torch.arange(num_negatives, device=first.device) * bank_stride
        )
        bank_indices = (
            negative_offsets[:, None] + global_points[None, :]
        ) % bank_size

        if source_point_offset is not None:
            if negative_anchor_source_ids is None:
                raise ValueError(
                    "排除评估正样本时必须提供 negative_anchor_source_ids"
                )
            if source_point_offset < 0:
                raise ValueError("source_point_offset 不能为负")
            if negative_anchor_source_ids.ndim != 1 or len(
                negative_anchor_source_ids
            ) != bank_size:
                raise ValueError(
                    "negative_anchor_source_ids 必须是与 bank 等长的一维张量"
                )
            if bank_size < 2:
                raise ValueError("排除自身匹配至少需要两个 bank anchor")

            bank_source_ids = negative_anchor_source_ids.to(
                device=first.device,
                dtype=torch.long,
            )
            current_source_ids = torch.arange(
                source_point_offset,
                source_point_offset + point_count,
                device=first.device,
            )
            self_matches = (
                bank_source_ids[bank_indices] == current_source_ids[None, :]
            )
            # bank 由 randperm 无放回采样，source ID 唯一；因此碰到自己的
            # 正样本时顺延一个位置即可严格避开，且只增加 M×(B·L) 次整数比较。
            bank_indices = torch.where(
                self_matches,
                (bank_indices + 1) % bank_size,
                bank_indices,
            )

        negative_anchors = bank[bank_indices].reshape(
            num_negatives,
            batch,
            length,
            self.feature_dim,
        )
        expanded_first = first.unsqueeze(0).expand(num_negatives, -1, -1, -1)
        return self.score(expanded_first, negative_anchors)

    def _update_ema(self, current: Tensor) -> None:
        with torch.no_grad():
            current = current.detach().to(self.ema_exp_marginal)
            if not bool(self.ema_initialized.item()):
                self.ema_exp_marginal.copy_(current)
                self.ema_initialized.fill_(True)
            else:
                self.ema_exp_marginal.mul_(self.ema_decay).add_(
                    current,
                    alpha=1.0 - self.ema_decay,
                )

    def _dv_local_mi(
        self,
        joint_scores: Tensor,
        negative_scores: Tensor,
        *,
        update_ema: bool,
    ) -> Tensor:
        # The product-of-marginals expectation covers M, B and L together.
        # Each point contributes its joint score minus the same log normalizer.
        # Keep exp/log/reductions in at least fp32 under AMP.
        joint_scores = joint_scores.to(
            dtype=torch.promote_types(joint_scores.dtype, torch.float32)
        )
        negative_scores = negative_scores.to(dtype=joint_scores.dtype)
        log_mean_exp = torch.logsumexp(negative_scores.reshape(-1), dim=0) - math.log(
            negative_scores.numel()
        )
        local_value = joint_scores - log_mean_exp

        # Frozen-critic encoder updates use the exact empirical DV gradient.
        # Evaluation never reads or mutates a stale training EMA denominator.
        if not update_ema:
            return local_value

        # Standard MINE critic update: EMA corrects the stochastic denominator
        # gradient, while the reported value remains the empirical global DV.
        current_exp_mean = negative_scores.exp().mean()
        self._update_ema(current_exp_mean)
        denominator = self.ema_exp_marginal.detach().clone().clamp_min(
            torch.finfo(current_exp_mean.dtype).tiny
        )
        proxy_log = current_exp_mean / denominator
        corrected_log = log_mean_exp.detach() + (proxy_log - proxy_log.detach())
        return joint_scores - corrected_log

    @staticmethod
    def _infonce_local_mi(
        joint_scores: Tensor,
        negative_scores: Tensor,
    ) -> Tensor:
        logits = torch.cat((joint_scores.unsqueeze(0), negative_scores), dim=0)
        return (
            joint_scores
            - torch.logsumexp(logits, dim=0)
            + math.log(logits.shape[0])
        )

    def forward(
        self,
        first: Tensor,
        second: Tensor,
        *,
        update_ema: bool = False,
        num_negatives: int | None = None,
        generator: torch.Generator | None = None,
        negative_anchor_bank: Tensor | None = None,
        point_offset: int = 0,
        negative_anchor_source_ids: Tensor | None = None,
        source_point_offset: int | None = None,
    ) -> CriticEstimate:
        if first.ndim != 3 or second.ndim != 3:
            raise ValueError("MINE 输入必须是 (B,L,D)")
        negative_count = num_negatives or self.num_negatives
        if negative_count <= 0:
            raise ValueError("num_negatives 必须为正整数")

        joint_scores = self.score(first, second)
        negative_scores = (
            self._negative_scores(
                first,
                second,
                num_negatives=negative_count,
                generator=generator,
            )
            if negative_anchor_bank is None
            else self._negative_scores_from_bank(
                first,
                negative_anchor_bank,
                num_negatives=negative_count,
                point_offset=point_offset,
                negative_anchor_source_ids=negative_anchor_source_ids,
                source_point_offset=source_point_offset,
            )
        )
        if self.estimator == "dv":
            local_mi = self._dv_local_mi(
                joint_scores,
                negative_scores,
                update_ema=update_ema,
            )
            return CriticEstimate(
                local_mi=local_mi,
                mi=local_mi.mean(),
                joint_scores=joint_scores.detach().to(dtype=local_mi.dtype),
                marginal_exp=(
                    negative_scores.detach().to(dtype=local_mi.dtype).exp().mean(dim=0)
                ),
            )
        else:
            local_mi = self._infonce_local_mi(joint_scores, negative_scores)
        return CriticEstimate(local_mi=local_mi, mi=local_mi.mean())


class MINEEnsemble(nn.Module):
    """为每个时间尺度持有一个互不共享参数的 critic。"""

    def __init__(
        self,
        num_scales: int,
        feature_dim: int,
        *,
        hidden_dim: int = 256,
        num_negatives: int = 8,
        estimator: MIEstimator = "dv",
        ema_decay: float = 0.99,
    ) -> None:
        super().__init__()
        if num_scales <= 0:
            raise ValueError("num_scales 必须为正整数")
        self.num_scales = num_scales
        self.feature_dim = feature_dim
        # 每个尺度一个 critic
        self.critics = nn.ModuleList(
            MINECritic(
                feature_dim,
                hidden_dim=hidden_dim,
                num_negatives=num_negatives,
                estimator=estimator,
                ema_decay=ema_decay,
            )
            for _ in range(num_scales)
        )

    def forward(
        self,
        scale_features: list[Tensor],
        anchor: Tensor,
        *,
        shuffled_anchor: bool = False,
        update_ema: bool = False,
        num_negatives: int | None = None,
        generator: torch.Generator | None = None,
        negative_anchor_bank: Tensor | None = None,
        point_offset: int = 0,
        negative_anchor_source_ids: Tensor | None = None,
        source_point_offset: int | None = None,
    ) -> EnsembleEstimate:
        if len(scale_features) != self.num_scales:
            raise ValueError(
                f"需要 {self.num_scales} 个尺度，实际得到 {len(scale_features)}"
            )
        if shuffled_anchor:
            # 只破坏 joint pair 的样本语义；时间轴、负样本数量和计算图不变。
            anchor = _shuffle_anchor_in_batch(anchor, generator=generator)
        local_estimates: list[Tensor] = []
        scale_estimates: list[Tensor] = []
        joint_statistics: list[Tensor] = []
        marginal_statistics: list[Tensor] = []
        for critic, features in zip(self.critics, scale_features, strict=True):
            estimate = critic(
                features,
                anchor,
                update_ema=update_ema,
                num_negatives=num_negatives,
                generator=generator,
                negative_anchor_bank=negative_anchor_bank,
                point_offset=point_offset,
                negative_anchor_source_ids=negative_anchor_source_ids,
                source_point_offset=source_point_offset,
            )
            local_estimates.append(estimate.local_mi)
            scale_estimates.append(estimate.mi)
            if estimate.joint_scores is not None and estimate.marginal_exp is not None:
                joint_statistics.append(estimate.joint_scores)
                marginal_statistics.append(estimate.marginal_exp)

        local_mi = torch.stack(local_estimates, dim=0)
        per_scale_mi = torch.stack(scale_estimates, dim=0)
        return EnsembleEstimate(
            local_mi=local_mi,
            per_scale_mi=per_scale_mi,
            info_loss=-per_scale_mi.mean(),
            joint_scores=(
                torch.stack(joint_statistics)
                if len(joint_statistics) == self.num_scales else None
            ),
            marginal_exp=(
                torch.stack(marginal_statistics)
                if len(marginal_statistics) == self.num_scales else None
            ),
        )
