# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Load-aware replicated expert placement adapted from Zepp.

Replica counts follow greedy ``argmax(load / replicas)``. Replicas of one
expert prefer distinct nodes so locality routing can keep tokens on-node.
Leftover physical slots are filled so every vLLM EPLB slot holds a logical
expert. The result is a deterministic function of the demand histogram.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import torch

SHARE_BITS = 20


@dataclass
class Placement:
    """Physical placement tables in Zepp slot order."""

    p2l: torch.Tensor
    l2p: torch.Tensor
    lcnts: torch.Tensor
    stats: dict

    @property
    def num_experts(self) -> int:
        return int(self.lcnts.numel())


def demand_histogram(topk_all: torch.Tensor, ranks_per_node: int, num_experts: int) -> torch.Tensor:
    """Per-node expert demand ``[num_nodes, num_experts]`` from ``[ranks, tokens, topk]``."""
    ranks, tokens, topk = topk_all.shape
    if ranks_per_node <= 0 or ranks % ranks_per_node:
        raise ValueError("ranks must be divisible by ranks_per_node")
    num_nodes = ranks // ranks_per_node
    ids = topk_all.long()
    valid = (ids >= 0) & (ids < num_experts)
    flat = ids.reshape(-1)
    token_index = torch.arange(ranks * tokens, device=ids.device, dtype=torch.int64).repeat_interleave(topk)
    node_index = token_index // (ranks_per_node * tokens)
    hist = torch.zeros(num_nodes * num_experts, dtype=torch.int64, device=ids.device)
    if bool(valid.reshape(-1).any()):
        chosen = valid.reshape(-1)
        hist.index_add_(
            0,
            node_index[chosen] * num_experts + flat[chosen],
            torch.ones(int(chosen.sum()), dtype=torch.int64, device=ids.device),
        )
    return hist.view(num_nodes, num_experts)


def replica_counts(load: torch.Tensor, max_replicas: int, total_slots: int) -> torch.Tensor:
    """Greedy extra replicas for the expert with the highest load per replica."""
    num_experts = int(load.numel())
    if total_slots < num_experts:
        raise ValueError("fewer physical slots than logical experts")
    if max_replicas < 1:
        raise ValueError("max_replicas must be positive")
    loads = [int(v) for v in load.tolist()]
    counts = [1] * num_experts
    heap = [(-(loads[expert] << SHARE_BITS), expert) for expert in range(num_experts)]
    heapq.heapify(heap)
    extra = total_slots - num_experts
    while extra > 0 and heap:
        _, expert = heapq.heappop(heap)
        if counts[expert] >= max_replicas:
            continue
        counts[expert] += 1
        extra -= 1
        if counts[expert] < max_replicas:
            heapq.heappush(heap, (-((loads[expert] << SHARE_BITS) // counts[expert]), expert))
    return torch.tensor(counts, dtype=torch.int64)


def _assign_nodes(
    hist: torch.Tensor,
    counts: torch.Tensor,
    slots_per_node: int,
) -> torch.Tensor:
    """Return ``ion[expert, node]`` with at most one replica of an expert per node."""
    num_nodes, num_experts = hist.shape
    load = hist.sum(0)
    share = (load << SHARE_BITS) // counts.clamp(min=1)
    order = torch.argsort(
        share * num_experts + (num_experts - 1 - torch.arange(num_experts, dtype=torch.int64)),
        descending=True,
        stable=True,
    ).tolist()
    affinity = hist.t().tolist()
    count_list = counts.tolist()
    share_list = share.tolist()
    free = [slots_per_node] * num_nodes
    node_load = [0] * num_nodes
    hosted_nodes: list[list[int]] = [[] for _ in range(num_experts)]
    for expert in order:
        for _ in range(count_list[expert]):
            best_node, best_affinity, best_load = -1, -1, 0
            for node in range(num_nodes):
                if free[node] <= 0 or node in hosted_nodes[expert]:
                    continue
                node_affinity = affinity[expert][node]
                if node_affinity > best_affinity or (
                    node_affinity == best_affinity and (best_node < 0 or node_load[node] < best_load)
                ):
                    best_node, best_affinity, best_load = node, node_affinity, node_load[node]
            if best_node < 0:
                break
            hosted_nodes[expert].append(best_node)
            free[best_node] -= 1
            node_load[best_node] += share_list[expert]
    ion = torch.zeros(num_experts, num_nodes, dtype=torch.bool)
    for expert, nodes in enumerate(hosted_nodes):
        if not nodes:
            raise RuntimeError(f"logical expert {expert} received no replica")
        ion[expert, nodes] = True
    return ion


def _snake_ranks(
    ion: torch.Tensor,
    load: torch.Tensor,
    counts: torch.Tensor,
    ranks_per_node: int,
) -> tuple[list[int], list[int]]:
    """Place each node's instances onto ranks in snake order."""
    experts, nodes = ion.nonzero(as_tuple=True)
    share = (load << SHARE_BITS) // counts.clamp(min=1)
    share_max = int(share.max()) + 2 if share.numel() else 2
    order_key = (nodes * share_max + (share_max - 1 - share[experts])) * ion.shape[0] + experts
    order = torch.argsort(order_key, stable=True)
    placed_experts: list[int] = []
    placed_ranks: list[int] = []
    seen = [0] * int(ion.shape[1])
    for index in order.tolist():
        expert = int(experts[index])
        node = int(nodes[index])
        position = seen[node]
        seen[node] += 1
        lane = position % ranks_per_node
        if (position // ranks_per_node) % 2 == 1:
            lane = ranks_per_node - 1 - lane
        placed_experts.append(expert)
        placed_ranks.append(node * ranks_per_node + lane)
    return placed_experts, placed_ranks


def _fill_empty_slots(
    p2l: np.ndarray,
    load: np.ndarray,
    ranks: int,
    slots_per_rank: int,
    max_replicas: int,
) -> None:
    """Fill unused slots with extra replicas, preferring hot experts."""
    replica_count = np.bincount(p2l[p2l >= 0], minlength=load.shape[0])
    for rank in range(ranks):
        start = rank * slots_per_rank
        hosted = set(int(expert) for expert in p2l[start : start + slots_per_rank] if expert >= 0)
        empty = [slot for slot in range(start, start + slots_per_rank) if p2l[slot] < 0]
        if not empty:
            continue
        candidates = sorted(
            range(load.shape[0]),
            key=lambda expert: (
                expert in hosted,
                replica_count[expert] >= max_replicas,
                -(int(load[expert]) / max(int(replica_count[expert]), 1)),
                expert,
            ),
        )
        for slot in empty:
            chosen = None
            for expert in candidates:
                if expert in hosted:
                    continue
                if replica_count[expert] >= max_replicas:
                    continue
                chosen = expert
                break
            if chosen is None:
                for expert in candidates:
                    if expert not in hosted:
                        chosen = expert
                        break
            if chosen is None:
                chosen = int(np.argmax(load))
            p2l[slot] = chosen
            hosted.add(chosen)
            replica_count[chosen] += 1


def rebuild_l2p(p2l: torch.Tensor, num_experts: int, ranks: int) -> torch.Tensor:
    """Build ``l2p[expert, replica]`` with physical slots in ascending order."""
    mapping = p2l.cpu().numpy().astype(np.int64)
    physical = np.nonzero(mapping >= 0)[0]
    experts = mapping[physical]
    order = np.argsort(experts, kind="stable")
    experts, physical = experts[order], physical[order]
    columns = np.arange(experts.size) - np.searchsorted(experts, experts, side="left")
    width = max(ranks, int(columns.max()) + 1 if columns.size else 1)
    l2p = np.full((num_experts, width), -1, dtype=np.int32)
    l2p[experts, columns] = physical
    return torch.from_numpy(l2p)


def solve_placement(
    hist: torch.Tensor,
    ranks_per_node: int,
    slots_per_rank: int,
    max_replicas: int | None = None,
) -> Placement:
    """Compute a deterministic placement from a per-node demand histogram."""
    if hist.ndim != 2:
        raise ValueError("hist must be [num_nodes, num_experts]")
    num_nodes, num_experts = hist.shape
    if ranks_per_node <= 0 or slots_per_rank <= 0:
        raise ValueError("ranks_per_node and slots_per_rank must be positive")
    ranks = num_nodes * ranks_per_node
    total_slots = ranks * slots_per_rank
    replica_cap = num_nodes if max_replicas is None else min(num_nodes, max_replicas)
    replica_cap = max(1, min(replica_cap, total_slots))
    hist = hist.to(dtype=torch.int64, device="cpu")
    load = hist.sum(0)
    counts = replica_counts(load, replica_cap, total_slots)
    ion = _assign_nodes(hist, counts, ranks_per_node * slots_per_rank)
    realized = ion.long().sum(1).clamp(min=1)
    experts, rank_ids = _snake_ranks(ion, load, realized, ranks_per_node)
    p2l = np.full(total_slots, -1, dtype=np.int64)
    occupied = [0] * ranks
    for expert, rank in zip(experts, rank_ids, strict=True):
        slot = occupied[rank]
        if slot >= slots_per_rank:
            continue
        p2l[rank * slots_per_rank + slot] = expert
        occupied[rank] += 1
    fill_cap = total_slots if max_replicas is None else max(max_replicas, 1)
    _fill_empty_slots(p2l, load.numpy(), ranks, slots_per_rank, fill_cap)
    if np.any(p2l < 0):
        raise RuntimeError("placement left an empty physical slot")
    p2l_tensor = torch.from_numpy(p2l.astype(np.int32))
    lcnts = torch.bincount(p2l_tensor.long(), minlength=num_experts).to(torch.int32)
    l2p = rebuild_l2p(p2l_tensor, num_experts, ranks)
    remote_rows = int((hist * (~ion).t().long()).sum())
    return Placement(
        p2l_tensor,
        l2p,
        lcnts,
        {
            "replicas": int(lcnts.sum()) - num_experts,
            "c_max": int(lcnts.max()),
            "remote_rows_predicted": remote_rows,
        },
    )


def placement_from_physical_map(
    physical_to_logical: torch.Tensor,
    num_experts: int,
    ranks: int,
) -> Placement:
    """Rebuild placement tables from a vLLM physical-to-logical map."""
    p2l = physical_to_logical.to(dtype=torch.int32, device="cpu").reshape(-1)
    if p2l.numel() % ranks:
        raise ValueError("physical map length must be divisible by the EP size")
    lcnts = torch.zeros(num_experts, dtype=torch.int32)
    valid = p2l >= 0
    if bool(valid.any()):
        lcnts.index_add_(0, p2l[valid].long(), torch.ones(int(valid.sum()), dtype=torch.int32))
    return Placement(p2l, rebuild_l2p(p2l, num_experts, ranks), lcnts, {})
