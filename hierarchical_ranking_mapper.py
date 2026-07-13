"""
hierarchical_ranking_mapper.py
==============================

把 Cell logits 转换为 PCI / Site 排名的纯 PyTorch 实现。

核心规则：

    1. 根据 Cell logits 从高到低得到 Cell 排名；
    2. 将 Cell 排名映射为 PCI / Site ID 序列；
    3. 按"首次出现顺序"对 PCI / Site ID 保序去重；
    4. 得到 PCI / Site 排名；
    5. 取每个 PCI / Site 下 logits 最大的 Cell 作为代表分数。

注意：

    - 不对同一 PCI / Site 下多个 Cell 的 logits 求和；
    - 不根据每个 PCI / Site 包含的 Cell 数量调整排名；
    - 数学上等价于：
          rank(pci)   = min { rank(cell) | cell 属于该 pci }
          rank(site)  = min { rank(cell) | cell 属于该 site }
      然后按该最小排名升序排列。
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


# ---------------------------------------------------------------------------
# 保序去重：对最后一维排名执行 stable unique
# ---------------------------------------------------------------------------


def stable_unique_ranking(
    ranked_group_ids: torch.Tensor,
    num_groups: int,
    max_output_length: Optional[int] = None,
    padding_value: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    对最后一维的类别排名执行保序去重。

    示例：
        [0, 2, 2, 1, 0] -> [0, 2, 1]

    Args:
        ranked_group_ids:
            形状为 ``[..., K]`` 的整型张量，最后一维表示排名顺序，
            越靠前排名越高。
        num_groups:
            PCI 或 Site 的类别总数（也即 group 类别数）。
        max_output_length:
            最多输出多少个去重后的类别。
            为 ``None`` 时，输出长度为 ``num_groups``。
        padding_value:
            无效位置的填充值，默认 ``-1``。

    Returns:
        unique_ranking:
            保序去重后的排名，形状 ``[..., output_length]``。
        valid_mask:
            有效位置掩码，形状 ``[..., output_length]``。
        first_positions:
            每个输出类别在原始序列中第一次出现的位置，
            形状 ``[..., output_length]``。
            无效类别对应位置为 ``K``。
    """
    # ---------- 输入检查 ----------
    if not isinstance(ranked_group_ids, torch.Tensor):
        raise TypeError(
            f"ranked_group_ids 必须是 torch.Tensor，当前类型: {type(ranked_group_ids).__name__}"
        )
    if ranked_group_ids.dim() < 1:
        raise ValueError("ranked_group_ids 至少需要 1 维")
    if ranked_group_ids.numel() == 0:
        raise ValueError("ranked_group_ids 不允许为空")
    if not torch.is_floating_point(torch.tensor(0.0)) and False:
        # 保留结构占位，实际不做浮点判断。
        pass

    if not isinstance(num_groups, int) or num_groups <= 0:
        raise ValueError(f"num_groups 必须为正整数，当前: {num_groups}")
    if max_output_length is not None and (
        not isinstance(max_output_length, int) or max_output_length <= 0
    ):
        raise ValueError(
            f"max_output_length 必须为正整数或 None，当前: {max_output_length}"
        )

    # ---------- 准备形状 ----------
    # 把输入展平为 [N, K]，最后再还原 batch 维度。
    # N = 乘积(除最后一维外的所有维度)
    original_shape = ranked_group_ids.shape
    ranking_length = original_shape[-1]
    num_rows = 1
    for d in original_shape[:-1]:
        num_rows *= d

    flat_ids = ranked_group_ids.reshape(num_rows, ranking_length).to(torch.long)

    if flat_ids.numel() == 0:
        raise ValueError("ranked_group_ids 在最后一维长度 K 上不能为 0")

    # 范围检查：所有 ID 必须落在 [0, num_groups)
    if int(flat_ids.min()) < 0 or int(flat_ids.max()) >= num_groups:
        raise ValueError(
            f"ranked_group_ids 中存在超出 [0, {num_groups}) 范围的 ID: "
            f"min={int(flat_ids.min())}, max={int(flat_ids.max())}"
        )

    device = flat_ids.device
    # 同一 device 上用 long 类型构造位置向量。
    positions = torch.arange(
        ranking_length, device=device, dtype=torch.long
    ).unsqueeze(0).expand(num_rows, -1)

    # ---------- 计算每个 group 第一次出现的位置 ----------
    # 初始化为 K，表示"该 group 没有出现"。
    first_positions_per_group = torch.full(
        (num_rows, num_groups),
        fill_value=ranking_length,
        device=device,
        dtype=torch.long,
    )

    if hasattr(first_positions_per_group, "scatter_reduce_"):
        # 新版 PyTorch（>=1.12）支持 scatter_reduce_。
        # 使用 amin 取每个 group 在排名序列中第一次出现的位置。
        first_positions_per_group.scatter_reduce_(
            dim=1,
            index=flat_ids,
            src=positions,
            reduce="amin",
            include_self=True,
        )
    else:
        # 兼容旧版 PyTorch：仅在 K 维度上循环，batch 维度并行。
        for k in range(ranking_length):
            cur_ids = flat_ids[:, k]  # [N]
            cur_pos = positions[:, k]  # [N]
            # 先把当前 group 的"第一次出现"记为 k
            first_positions_per_group.scatter_(
                dim=1,
                index=cur_ids.unsqueeze(1),
                src=cur_pos.unsqueeze(1),
            )
            # 再用 amin 与已有值比较，避免覆盖更小的位置
            existing = torch.gather(
                first_positions_per_group, dim=1, index=cur_ids.unsqueeze(1)
            )
            min_pos = torch.minimum(existing, cur_pos.unsqueeze(1))
            first_positions_per_group.scatter_(
                dim=1,
                index=cur_ids.unsqueeze(1),
                src=min_pos,
            )

    # ---------- 排序：按 first_position 升序 ----------
    sorted_positions, sorted_group_ids = torch.sort(
        first_positions_per_group, dim=-1
    )

    # ---------- 构造输出 ----------
    output_length = num_groups if max_output_length is None else min(
        num_groups, max_output_length
    )
    sorted_positions = sorted_positions[:, :output_length]
    sorted_group_ids = sorted_group_ids[:, :output_length]

    valid_mask = sorted_positions < ranking_length  # [N, output_length]

    # 无效位置填充 padding_value
    output_ranking = torch.where(
        valid_mask,
        sorted_group_ids,
        torch.full_like(sorted_group_ids, fill_value=padding_value),
    )

    # 还原到原始 batch 形状
    output_shape = original_shape[:-1] + (output_length,)
    output_ranking = output_ranking.reshape(output_shape)
    valid_mask = valid_mask.reshape(output_shape)
    sorted_positions = sorted_positions.reshape(output_shape)

    return output_ranking, valid_mask, sorted_positions


# ---------------------------------------------------------------------------
# 主模块
# ---------------------------------------------------------------------------


class HierarchicalRankingMapper(nn.Module):
    """
    根据 Cell logits 计算 Cell / PCI / Site 排名及其代表分数。

    使用示例：

        >>> mapper = HierarchicalRankingMapper(cell_to_pci, cell_to_site)
        >>> out = mapper(cell_logits, cell_topk=5, pci_topk=3)
        >>> out["pci_ranking"]
    """

    def __init__(
        self,
        cell_to_pci: torch.Tensor,
        cell_to_site: torch.Tensor,
        num_pcis: Optional[int] = None,
        num_sites: Optional[int] = None,
    ) -> None:
        super().__init__()

        # ---------- 通用检查 ----------
        if not isinstance(cell_to_pci, torch.Tensor):
            raise TypeError(
                "cell_to_pci 必须是 torch.Tensor，"
                f"当前类型: {type(cell_to_pci).__name__}"
            )
        if not isinstance(cell_to_site, torch.Tensor):
            raise TypeError(
                "cell_to_site 必须是 torch.Tensor，"
                f"当前类型: {type(cell_to_site).__name__}"
            )
        if cell_to_pci.dim() != 1:
            raise ValueError(
                f"cell_to_pci 必须是一维张量，当前维度: {cell_to_pci.dim()}"
            )
        if cell_to_site.dim() != 1:
            raise ValueError(
                f"cell_to_site 必须是一维张量，当前维度: {cell_to_site.dim()}"
            )

        cell_to_pci_long = cell_to_pci.detach().to(torch.long).clone()
        cell_to_site_long = cell_to_site.detach().to(torch.long).clone()

        num_cells = cell_to_pci_long.shape[0]
        if num_cells == 0:
            raise ValueError("cell_to_pci 不允许为空")
        if cell_to_site_long.shape[0] != num_cells:
            raise ValueError(
                "cell_to_pci 与 cell_to_site 长度不一致: "
                f"{num_cells} vs {cell_to_site_long.shape[0]}"
            )

        # 检查映射值非负
        if int(cell_to_pci_long.min()) < 0:
            raise ValueError("cell_to_pci 中存在负数 ID")
        if int(cell_to_site_long.min()) < 0:
            raise ValueError("cell_to_site 中存在负数 ID")

        # 推断 num_pcis / num_sites
        inferred_num_pcis = int(cell_to_pci_long.max()) + 1
        inferred_num_sites = int(cell_to_site_long.max()) + 1

        if num_pcis is None:
            num_pcis = inferred_num_pcis
        if num_sites is None:
            num_sites = inferred_num_sites

        if not isinstance(num_pcis, int) or num_pcis <= 0:
            raise ValueError(f"num_pcis 必须为正整数，当前: {num_pcis}")
        if not isinstance(num_sites, int) or num_sites <= 0:
            raise ValueError(f"num_sites 必须为正整数，当前: {num_sites}")

        # 推断范围不能超过 num_pcis / num_sites
        if inferred_num_pcis > num_pcis:
            raise ValueError(
                f"cell_to_pci 中最大 ID={inferred_num_pcis - 1} 超出 num_pcis={num_pcis}"
            )
        if inferred_num_sites > num_sites:
            raise ValueError(
                f"cell_to_site 中最大 ID={inferred_num_sites - 1} 超出 num_sites={num_sites}"
            )

        self.num_cells = num_cells
        self.num_pcis = num_pcis
        self.num_sites = num_sites

        # 使用 buffer 注册映射表，module.cuda() / module.to(device) 会自动迁移。
        self.register_buffer("cell_to_pci", cell_to_pci_long)
        self.register_buffer("cell_to_site", cell_to_site_long)

    # -----------------------------------------------------------------------
    # forward
    # -----------------------------------------------------------------------

    def forward(
        self,
        cell_logits: torch.Tensor,
        cell_topk: Optional[int] = None,
        pci_topk: Optional[int] = None,
        site_topk: Optional[int] = None,
    ) -> dict:
        """
        计算 Cell / PCI / Site 排名。

        Args:
            cell_logits:
                形状 ``[B, num_cells]`` 或 ``[B, T, num_cells]`` 的浮点张量。
            cell_topk:
                只考虑排名前 K 的 Cell；``None`` 表示使用全部 Cell。
            pci_topk:
                PCI 排名最多保留前 K 个；``None`` 表示保留全部。
            site_topk:
                Site 排名最多保留前 K 个；``None`` 表示保留全部。

        Returns:
            dict，包含：

            - ``cell_ranking``：``[..., cell_topk or num_cells]``
            - ``cell_ranking_scores``：对应 Cell 的 logits
            - ``ranked_pci_sequence``：映射后的 PCI 序列
            - ``pci_ranking`` / ``pci_valid_mask`` / ``pci_first_positions``
            - ``pci_ranking_scores``
            - ``ranked_site_sequence``：映射后的 Site 序列
            - ``site_ranking`` / ``site_valid_mask`` / ``site_first_positions``
            - ``site_ranking_scores``
        """
        # ---------- 输入检查 ----------
        if not isinstance(cell_logits, torch.Tensor):
            raise TypeError(
                "cell_logits 必须是 torch.Tensor，"
                f"当前类型: {type(cell_logits).__name__}"
            )
        if cell_logits.dim() not in (2, 3):
            raise ValueError(
                f"cell_logits 必须为 2 维或 3 维，当前维度: {cell_logits.dim()}"
            )
        if not torch.is_floating_point(cell_logits):
            raise ValueError(
                f"cell_logits 必须是浮点张量，当前 dtype: {cell_logits.dtype}"
            )
        if cell_logits.shape[-1] != self.num_cells:
            raise ValueError(
                f"cell_logits 最后一维 {cell_logits.shape[-1]} 与 num_cells "
                f"{self.num_cells} 不一致"
            )
        if cell_logits.numel() == 0:
            raise ValueError("cell_logits 不允许为空")

        if cell_topk is not None:
            if not isinstance(cell_topk, int):
                raise TypeError(f"cell_topk 必须为 int 或 None，当前: {type(cell_topk).__name__}")
            if cell_topk <= 0:
                raise ValueError(f"cell_topk 必须为正整数，当前: {cell_topk}")
            if cell_topk > self.num_cells:
                raise ValueError(
                    f"cell_topk={cell_topk} 不能超过 num_cells={self.num_cells}"
                )

        if pci_topk is not None:
            if not isinstance(pci_topk, int):
                raise TypeError(f"pci_topk 必须为 int 或 None，当前: {type(pci_topk).__name__}")
            if pci_topk <= 0:
                raise ValueError(f"pci_topk 必须为正整数，当前: {pci_topk}")

        if site_topk is not None:
            if not isinstance(site_topk, int):
                raise TypeError(f"site_topk 必须为 int 或 None，当前: {type(site_topk).__name__}")
            if site_topk <= 0:
                raise ValueError(f"site_topk 必须为正整数，当前: {site_topk}")

        # ---------- 1. 计算 Cell 排名 ----------
        if cell_topk is None:
            # 全部 Cell
            sorted_cell_scores, cell_ranking = torch.sort(
                cell_logits, dim=-1, descending=True, stable=True
            )
        else:
            sorted_cell_scores, cell_ranking = torch.topk(
                cell_logits, k=cell_topk, dim=-1, largest=True, sorted=True
            )

        # ---------- 2. 映射为 PCI / Site 序列 ----------
        # 映射表与 cell_logits 在同一 device 上（用户调用 module.to(device) 后即生效）。
        ranked_pci_sequence = self.cell_to_pci[cell_ranking]
        ranked_site_sequence = self.cell_to_site[cell_ranking]

        # ---------- 3. 保序去重 ----------
        pci_ranking, pci_valid_mask, pci_first_positions = stable_unique_ranking(
            ranked_group_ids=ranked_pci_sequence,
            num_groups=self.num_pcis,
            max_output_length=pci_topk,
            padding_value=-1,
        )

        site_ranking, site_valid_mask, site_first_positions = stable_unique_ranking(
            ranked_group_ids=ranked_site_sequence,
            num_groups=self.num_sites,
            max_output_length=site_topk,
            padding_value=-1,
        )

        # ---------- 4. 代表分数 ----------
        # 每个 PCI / Site 第一次出现的位置对应的 Cell logit 即为代表分数。
        # first_positions 中，无效位置为 K（>= cell_topk / num_cells），
        # gather 后再用 float("-inf") 填充。
        neg_inf = float("-inf")
        pci_ranking_scores = self._gather_scores_by_first_position(
            sorted_cell_scores=sorted_cell_scores,
            first_positions=pci_first_positions,
            ranking_length=cell_ranking.shape[-1],
            neg_inf=neg_inf,
        )
        site_ranking_scores = self._gather_scores_by_first_position(
            sorted_cell_scores=sorted_cell_scores,
            first_positions=site_first_positions,
            ranking_length=cell_ranking.shape[-1],
            neg_inf=neg_inf,
        )

        return {
            "cell_ranking": cell_ranking,
            "cell_ranking_scores": sorted_cell_scores,

            "ranked_pci_sequence": ranked_pci_sequence,
            "pci_ranking": pci_ranking,
            "pci_valid_mask": pci_valid_mask,
            "pci_first_positions": pci_first_positions,
            "pci_ranking_scores": pci_ranking_scores,

            "ranked_site_sequence": ranked_site_sequence,
            "site_ranking": site_ranking,
            "site_valid_mask": site_valid_mask,
            "site_first_positions": site_first_positions,
            "site_ranking_scores": site_ranking_scores,
        }

    # -----------------------------------------------------------------------
    # 工具函数
    # -----------------------------------------------------------------------

    @staticmethod
    def _gather_scores_by_first_position(
        sorted_cell_scores: torch.Tensor,
        first_positions: torch.Tensor,
        ranking_length: int,
        neg_inf: float,
    ) -> torch.Tensor:
        """
        根据每个 PCI / Site 在 Cell 排名序列中第一次出现的位置，
        gather 对应 Cell 的 logit 作为该 PCI / Site 的代表分数。

        Args:
            sorted_cell_scores: ``[..., K]`` Cell 排名对应的 logits。
            first_positions: ``[..., output_length]`` 第一次出现的位置，
                无效位置为 ``>= K``。
            ranking_length: K（即 ``sorted_cell_scores.shape[-1]``）。
            neg_inf: 无效位置的填充分数。

        Returns:
            与 ``first_positions`` 同形状的代表分数张量。
        """
        # gather 策略：
        #   sorted_cell_scores 形状为 [..., K]
        #   first_positions    形状为 [..., output_length]
        # gather 要求维度数一致，所以先在 first_positions 后加一维变成 [..., output_length, 1]，
        # 同时把 sorted_cell_scores 扩展为 [..., output_length, K]，最后一维 gather K。
        # 注意：first_positions 中"无效位置"的值为 ranking_length (>= K)，会越界。
        # 因此先 clamp 到 [0, K-1]，gather 后用 -inf 覆盖无效位置。
        ranking_length_int = int(ranking_length)
        invalid = first_positions >= ranking_length_int
        clamped = torch.clamp(first_positions, max=ranking_length_int - 1)

        expanded_scores = sorted_cell_scores.unsqueeze(-2).expand(
            *sorted_cell_scores.shape[:-1], first_positions.shape[-1], sorted_cell_scores.shape[-1]
        )
        idx = clamped.unsqueeze(-1).expand(*clamped.shape, 1)
        gathered = torch.gather(expanded_scores, dim=-1, index=idx).squeeze(-1)

        # 无效位置 (first_positions >= K) 填为 -inf
        fill_value = torch.full_like(gathered, fill_value=neg_inf)
        out = torch.where(invalid, fill_value, gathered)
        return out


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------


def _run_basic_assertions() -> None:
    """基础稳定性 / 唯一性测试。"""
    print("== 测试 stable_unique_ranking ==")

    # 1) [0, 2, 2, 1, 0] -> [0, 2, 1]
    ids = torch.tensor([0, 2, 2, 1, 0], dtype=torch.long)
    unique, valid, first_pos = stable_unique_ranking(
        ranked_group_ids=ids, num_groups=4
    )
    assert unique.tolist() == [0, 2, 1, -1], f"got {unique.tolist()}"
    assert valid.tolist() == [True, True, True, False], f"got {valid.tolist()}"
    assert first_pos.tolist() == [0, 1, 3, 5], f"got {first_pos.tolist()}"

    # 2) [3, 3, 1, 2, 1, 0, 2] -> [3, 1, 2, 0]
    ids = torch.tensor([3, 3, 1, 2, 1, 0, 2], dtype=torch.long)
    unique, valid, first_pos = stable_unique_ranking(
        ranked_group_ids=ids, num_groups=4
    )
    assert unique.tolist() == [3, 1, 2, 0], f"got {unique.tolist()}"
    assert valid.tolist() == [True, True, True, True]
    assert first_pos.tolist() == [0, 2, 3, 5]

    # 3) 批量维度
    ids = torch.tensor(
        [
            [0, 2, 2, 1, 0],
            [1, 1, 3, 2, 3],
        ],
        dtype=torch.long,
    )
    unique, valid, _ = stable_unique_ranking(
        ranked_group_ids=ids, num_groups=4
    )
    assert unique.tolist() == [[0, 2, 1, -1], [1, 3, 2, -1]]
    assert valid.tolist() == [[True, True, True, False], [True, True, True, False]]

    # 4) max_output_length 截断
    unique, valid, _ = stable_unique_ranking(
        ranked_group_ids=torch.tensor([0, 2, 2, 1, 0], dtype=torch.long),
        num_groups=4,
        max_output_length=2,
    )
    assert unique.tolist() == [0, 2]
    assert valid.tolist() == [True, True]

    print("stable_unique_ranking 测试通过")


def _run_mapper_assertions() -> None:
    """主模块测试。"""
    print("== 测试 HierarchicalRankingMapper ==")

    cell_to_pci = torch.tensor(
        [0, 1, 0, 1, 1, 2, 1, 0, 1, 2],
        dtype=torch.long,
    )
    cell_to_site = torch.tensor(
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        dtype=torch.long,
    )

    cell_logits = torch.tensor(
        [[10.0, 7.0, 6.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 8.0]]
    )

    mapper = HierarchicalRankingMapper(cell_to_pci, cell_to_site)
    result = mapper(cell_logits, cell_topk=5, pci_topk=3, site_topk=2)

    assert result["cell_ranking"].tolist() == [[0, 5, 9, 1, 2]]
    assert result["ranked_pci_sequence"].tolist() == [[0, 2, 2, 1, 0]]
    assert result["pci_ranking"].tolist() == [[0, 2, 1]]
    assert result["pci_ranking_scores"].tolist() == [[10.0, 9.0, 7.0]]
    assert result["ranked_site_sequence"].tolist() == [[0, 1, 1, 0, 0]]
    assert result["site_ranking"].tolist() == [[0, 1]]
    assert result["site_ranking_scores"].tolist() == [[10.0, 9.0]]

    # ---- 不指定 cell_topk，使用全部 Cell ----
    result_full = mapper(cell_logits, cell_topk=None, pci_topk=None, site_topk=None)
    assert result_full["cell_ranking"].shape == (1, 10)
    assert result_full["pci_ranking"].shape == (1, 3)
    assert result_full["site_ranking"].shape == (1, 2)

    # ---- 三维输入 [B, T, C] ----
    cell_logits_3d = torch.tensor(
        [
            [
                [10.0, 7.0, 6.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 8.0],
                [8.0, 9.0, 7.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 5.0],
            ],
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            ],
        ]
    )
    result_3d = mapper(cell_logits_3d, cell_topk=5, pci_topk=2, site_topk=2)
    assert result_3d["cell_ranking"].shape == (2, 2, 5)
    assert result_3d["pci_ranking"].shape == (2, 2, 2)
    assert result_3d["site_ranking"].shape == (2, 2, 2)
    assert result_3d["pci_valid_mask"].shape == (2, 2, 2)
    assert result_3d["site_valid_mask"].shape == (2, 2, 2)

    # ---- FP16 / BF16 兼容性 ----
    for dtype in (torch.float16, torch.bfloat16):
        mapper_dtype = HierarchicalRankingMapper(cell_to_pci, cell_to_site)
        logits = cell_logits.to(dtype)
        result_dtype = mapper_dtype(logits, cell_topk=5, pci_topk=3, site_topk=2)
        # 数值允许误差，但 ID 与形状需一致
        assert result_dtype["cell_ranking"].tolist() == [[0, 5, 9, 1, 2]]
        assert result_dtype["pci_ranking"].tolist() == [[0, 2, 1]]

    print("HierarchicalRankingMapper 测试通过")


def _run_exception_assertions() -> None:
    """输入检查测试。"""
    print("== 测试输入检查 ==")

    cell_to_pci = torch.tensor([0, 1, 0], dtype=torch.long)
    cell_to_site = torch.tensor([0, 0, 0], dtype=torch.long)
    mapper = HierarchicalRankingMapper(cell_to_pci, cell_to_site)

    # logits 维度错误
    bad = torch.zeros(2, 2, 3, 3)
    try:
        mapper(bad)
    except ValueError as e:
        print(f"  期望异常 (维度): {e}")
    else:
        raise AssertionError("维度错误未触发异常")

    # logits dtype 错误
    bad = torch.zeros(1, 3, dtype=torch.long)
    try:
        mapper(bad)
    except ValueError as e:
        print(f"  期望异常 (dtype): {e}")
    else:
        raise AssertionError("dtype 错误未触发异常")

    # cell_topk <= 0
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    try:
        mapper(logits, cell_topk=0)
    except ValueError as e:
        print(f"  期望异常 (cell_topk<=0): {e}")
    else:
        raise AssertionError("cell_topk<=0 未触发异常")

    # cell_topk > num_cells
    try:
        mapper(logits, cell_topk=10)
    except ValueError as e:
        print(f"  期望异常 (cell_topk 超界): {e}")
    else:
        raise AssertionError("cell_topk 超界未触发异常")

    # pci_topk <= 0
    try:
        mapper(logits, pci_topk=0)
    except ValueError as e:
        print(f"  期望异常 (pci_topk<=0): {e}")
    else:
        raise AssertionError("pci_topk<=0 未触发异常")

    # site_topk <= 0
    try:
        mapper(logits, site_topk=0)
    except ValueError as e:
        print(f"  期望异常 (site_topk<=0): {e}")
    else:
        raise AssertionError("site_topk<=0 未触发异常")

    # 映射含负数
    try:
        HierarchicalRankingMapper(
            torch.tensor([0, -1, 0], dtype=torch.long),
            torch.tensor([0, 0, 0], dtype=torch.long),
        )
    except ValueError as e:
        print(f"  期望异常 (cell_to_pci 含负数): {e}")
    else:
        raise AssertionError("cell_to_pci 含负数未触发异常")

    # 映射长度不一致
    try:
        HierarchicalRankingMapper(
            torch.tensor([0, 1, 0], dtype=torch.long),
            torch.tensor([0, 0], dtype=torch.long),
        )
    except ValueError as e:
        print(f"  期望异常 (长度不一致): {e}")
    else:
        raise AssertionError("长度不一致未触发异常")

    # num_pcis 推断过小
    try:
        HierarchicalRankingMapper(
            torch.tensor([0, 2, 0], dtype=torch.long),
            torch.tensor([0, 0, 0], dtype=torch.long),
            num_pcis=1,
        )
    except ValueError as e:
        print(f"  期望异常 (num_pcis 推断超界): {e}")
    else:
        raise AssertionError("num_pcis 推断超界未触发异常")

    print("输入检查测试通过")


def _run_cuda_if_available() -> None:
    """若 CUDA 可用，在 GPU 上验证一次。"""
    if not torch.cuda.is_available():
        print("== CUDA 不可用，跳过 GPU 测试 ==")
        return

    print("== CUDA 可用，执行 GPU 测试 ==")
    cell_to_pci = torch.tensor(
        [0, 1, 0, 1, 1, 2, 1, 0, 1, 2],
        dtype=torch.long,
    )
    cell_to_site = torch.tensor(
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        dtype=torch.long,
    )
    mapper = HierarchicalRankingMapper(cell_to_pci, cell_to_site).cuda()
    logits = torch.tensor(
        [[10.0, 7.0, 6.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 8.0]],
        device="cuda",
    )
    result = mapper(logits, cell_topk=5, pci_topk=3, site_topk=2)
    assert result["cell_ranking"].tolist() == [[0, 5, 9, 1, 2]]
    assert result["pci_ranking"].tolist() == [[0, 2, 1]]
    assert result["pci_ranking_scores"].tolist() == [[10.0, 9.0, 7.0]]
    print("CUDA 测试通过")


if __name__ == "__main__":
    _run_basic_assertions()
    _run_mapper_assertions()
    _run_exception_assertions()
    _run_cuda_if_available()
    print("全部测试通过")