# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Zepp placement policy for Ascend EPLB."""

from __future__ import annotations

import torch
from vllm.distributed.eplb.policy import AbstractEplbPolicy, EplbStats

from vllm_ascend.ascend_config import ZeppConfig
from vllm_ascend.distributed.eplb.zepp.placement import placement_from_physical_map, solve_placement
from vllm_ascend.distributed.eplb.zepp.swap import decide_swaps


def _logical_loads(window: torch.Tensor) -> torch.Tensor:
    loads = window.detach().to(device="cpu", dtype=torch.float64)
    if loads.ndim == 3:
        loads = loads.sum(0)
    if loads.ndim != 2:
        raise ValueError("expert load window must be [layers, experts] or [samples, layers, experts]")
    return loads


def _moved_slots(old: torch.Tensor, new: torch.Tensor) -> int:
    return int((old.to(torch.int64) != new.to(torch.int64)).sum())


class ZeppEplbPolicy(AbstractEplbPolicy):
    """Place replicas for locality, then repair intra-node imbalance with swaps."""

    gates_itself = True

    def __init__(self, config: ZeppConfig | None = None) -> None:
        self.config = config or ZeppConfig()

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loads = _logical_loads(stats.global_expert_load_window)
        num_layers, num_experts = loads.shape
        num_replicas = int(stats.num_replicas)
        num_ranks = int(stats.num_gpus)
        num_nodes = int(stats.num_nodes)
        if num_ranks < 1 or num_replicas < num_experts or num_replicas % num_ranks:
            raise ValueError("Zepp requires equal rank capacity and at least one slot per expert")
        if num_nodes < 1 or num_ranks % num_nodes:
            raise ValueError("Zepp requires ranks to divide evenly across nodes")
        slots_per_rank = num_replicas // num_ranks
        ranks_per_node = num_ranks // num_nodes
        max_replicas = num_replicas - num_experts + 1
        placed = []
        old = None if old_global_expert_indices is None else old_global_expert_indices.cpu()
        if old is not None and (old.ndim != 2 or old.shape != (num_layers, num_replicas)):
            raise ValueError("current expert placement must be [layers, num_replicas]")
        for layer in range(num_layers):
            layer_load = loads[layer].clamp(min=0).round().to(torch.int64)
            # The upstream load window is global, so node affinity is uniform
            # and the leftover mass is assigned to node 0.
            hist = torch.div(layer_load.unsqueeze(0).expand(num_nodes, -1), num_nodes, rounding_mode="floor")
            hist = hist.contiguous()
            hist[0] += layer_load - hist.sum(0)
            candidate = solve_placement(hist, ranks_per_node, slots_per_rank, max_replicas=max_replicas).p2l.to(
                torch.int64
            )
            if self.config.swap and old is not None:
                current = placement_from_physical_map(old[layer], num_experts, num_ranks)
                swapped, _ = decide_swaps(
                    layer_load,
                    current,
                    ranks_per_node,
                    slots_per_rank,
                    self.config.router_c,
                )
                if swapped is not None and _moved_slots(old[layer], swapped.p2l) <= _moved_slots(old[layer], candidate):
                    placed.append(swapped.p2l.to(torch.int64))
                    continue
            placed.append(candidate)
        return torch.stack(placed, dim=0)
