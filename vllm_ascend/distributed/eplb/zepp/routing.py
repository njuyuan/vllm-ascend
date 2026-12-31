# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Locality-preferred replica routing with a relaxed load bound.

For expert ``e`` with demand ``D`` and ``c`` replicas the fair share is
``q = D / c``. Each replica stays inside
``[floor((1 - C) q), ceil((1 + C) q)]``. Among assignments that satisfy the
bound, rotation water-fill prefers the local rank, then the local node.
A vacate pass then tries to move a token's remote experts onto fewer nodes.
"""

from __future__ import annotations

import math

import torch

from vllm_ascend.distributed.eplb.zepp.placement import Placement


def c_rational(slack: float) -> tuple[int, int]:
    """Return routing slack as a reduced dyadic rational."""
    if not math.isfinite(slack) or slack < 0:
        raise ValueError(f"router_c must be finite and >= 0: {slack}")
    denominator = 1 << 16
    numerator = int(round(slack * denominator))
    if abs(numerator / denominator - slack) >= 1e-12:
        raise ValueError(f"router_c {slack} is not a dyadic rational")
    if numerator == 0:
        return 0, 1
    divisor = math.gcd(numerator, denominator)
    return numerator // divisor, denominator // divisor


def _ceil_div(numer: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    return -((-numer) // denom)


def route_bounds_per_expert(
    demand: torch.Tensor,
    replicas: torch.Tensor,
    slack_num: int,
    slack_den: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upper and lower replica-load bounds for each expert."""
    count = replicas.clamp(min=1)
    upper = _ceil_div((slack_den + slack_num) * demand, slack_den * count)
    lower = ((slack_den - slack_num) * demand) // (slack_den * count)
    upper = torch.where(replicas > 0, upper, torch.zeros_like(upper))
    lower = torch.where(replicas > 0, lower, torch.zeros_like(lower))
    return upper, lower


def instance_phys_of_rank(l2p: torch.Tensor, lcnts: torch.Tensor, slots_per_rank: int, ranks: int) -> torch.Tensor:
    """Map ``[expert, rank]`` to the physical slot, or ``-1``."""
    num_experts, width = l2p.shape
    device = l2p.device
    mapping = l2p.long()
    valid = (torch.arange(width, device=device).unsqueeze(0) < lcnts.long().unsqueeze(1)) & (mapping >= 0)
    expert_ids, replica_ids = valid.nonzero(as_tuple=True)
    physical = mapping[expert_ids, replica_ids]
    owner = physical // slots_per_rank
    if bool(((owner < 0) | (owner >= ranks)).any()):
        raise ValueError("placement slot is outside the EP rank range")
    table = torch.full((num_experts, ranks), -1, dtype=torch.int64, device=device)
    table[expert_ids, owner] = physical
    return table


def replica_table(instance_of_rank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hosted = instance_of_rank >= 0
    counts = hosted.long().sum(1)
    width = max(int(counts.max()), 1)
    ordinal = hosted.long().cumsum(1) - 1
    replicas = torch.full((instance_of_rank.shape[0], width), -1, dtype=torch.int64, device=instance_of_rank.device)
    expert_ids, rank_ids = hosted.nonzero(as_tuple=True)
    replicas[expert_ids, ordinal[expert_ids, rank_ids]] = rank_ids
    return replicas, counts


def demand_of(topk_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Count logical expert demand. ``topk_ids`` is ``[tokens, topk]`` or ``[ranks, tokens, topk]``."""
    if topk_ids.ndim == 2:
        ids = topk_ids.long().reshape(1, -1)
    elif topk_ids.ndim == 3:
        ids = topk_ids.long().reshape(topk_ids.shape[0], -1)
    else:
        raise ValueError("topk_ids must be 2D or 3D")
    ranks = ids.shape[0]
    demand = torch.zeros(ranks, num_experts, dtype=torch.int64, device=topk_ids.device)
    valid = (ids >= 0) & (ids < num_experts)
    for rank in range(ranks):
        chosen = ids[rank][valid[rank]]
        if chosen.numel():
            demand[rank].index_add_(0, chosen, torch.ones_like(chosen))
    return demand


def route_tables(
    demand: torch.Tensor,
    instance_of_rank: torch.Tensor,
    ranks_per_node: int,
    slack_num: int,
    slack_den: int,
) -> dict[str, torch.Tensor]:
    """Build the deterministic source-to-replica assignment counts."""
    ranks, num_experts = demand.shape
    if ranks % ranks_per_node:
        raise ValueError("ranks must be divisible by ranks_per_node")
    num_nodes = ranks // ranks_per_node
    demand = demand.long()
    replicas, counts = replica_table(instance_of_rank)
    width = replicas.shape[1]
    total = demand.sum(0)
    if bool(((counts[total > 0] < 1).any()).item()):
        raise RuntimeError("demand for an expert with no replica")
    upper, lower = route_bounds_per_expert(total, counts, slack_num, slack_den)
    valid = replicas >= 0
    fill = torch.zeros(num_experts, width, dtype=torch.int64)
    left = demand.t().contiguous()
    unassigned = total.clone()
    assignment = torch.zeros(num_experts, ranks, width, dtype=torch.int64)
    expert_ids = torch.arange(num_experts, dtype=torch.int64)
    for step in range(ranks):
        node_delta, lane_delta = step // ranks_per_node, step % ranks_per_node
        for replica_idx in range(width):
            dest = replicas[:, replica_idx]
            present = valid[:, replica_idx]
            dest_safe = torch.where(present, dest, torch.zeros_like(dest))
            dest_node, dest_lane = dest_safe // ranks_per_node, dest_safe % ranks_per_node
            source = ((dest_node - node_delta) % num_nodes) * ranks_per_node + (
                (dest_lane - lane_delta) % ranks_per_node
            )
            want = left[expert_ids, source]
            deficit = (lower.unsqueeze(1) - fill).clamp(min=0) * valid.long()
            deficit_total = deficit.sum(1)
            deficit_here = deficit[:, replica_idx]
            room = upper - fill[:, replica_idx]
            take = torch.minimum(torch.minimum(want, room), unassigned - (deficit_total - deficit_here))
            take = torch.where(present, take.clamp(min=0), torch.zeros_like(take))
            assignment[expert_ids, source, replica_idx] = take
            fill[:, replica_idx] += take
            left[expert_ids, source] -= take
            unassigned -= take
    if bool((unassigned != 0).any()) or bool((left != 0).any()):
        raise RuntimeError("routing left stranded demand")
    return {
        "assignment": assignment,
        "replicas": replicas,
        "counts": counts,
        "demand_total": total,
        "upper": upper,
        "lower": lower,
        "fill": fill,
    }


def _visit_order(replicas: torch.Tensor, ranks: int, ranks_per_node: int) -> torch.Tensor:
    num_nodes = ranks // ranks_per_node
    source = torch.arange(ranks, dtype=torch.int64).view(ranks, 1, 1)
    dest = replicas.unsqueeze(0)
    valid = dest >= 0
    dest_safe = torch.where(valid, dest, torch.zeros_like(dest))
    source_node, source_lane = source // ranks_per_node, source % ranks_per_node
    dest_node, dest_lane = dest_safe // ranks_per_node, dest_safe % ranks_per_node
    rounds = ((dest_node - source_node) % num_nodes) * ranks_per_node + ((dest_lane - source_lane) % ranks_per_node)
    rounds = torch.where(valid, rounds, torch.full_like(rounds, ranks + 1))
    return torch.argsort(rounds, dim=2, stable=True)


def _largest_remainder(total: int, weights: list[int]) -> list[int]:
    weight_sum = sum(weights)
    if total <= 0 or weight_sum <= 0:
        return [0] * len(weights)
    base = [total * weight // weight_sum for weight in weights]
    remain = total - sum(base)
    frac = [(total * weight) % weight_sum for weight in weights]
    order = sorted(range(len(weights)), key=lambda index: (-frac[index], index))
    for index in order[:remain]:
        base[index] += 1
    return base


def vacate_budgets(demand: torch.Tensor, tables: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows a source may move off or onto each replica without breaking the bounds."""
    ranks, num_experts = demand.shape
    assignment = tables["assignment"]
    fill, upper, lower, counts = tables["fill"], tables["upper"], tables["lower"], tables["counts"]
    width = tables["replicas"].shape[1]
    release = torch.zeros(num_experts, ranks, width, dtype=torch.int64)
    extra = torch.zeros(num_experts, ranks, width, dtype=torch.int64)
    demand_list = demand.t().tolist()
    assignment_list, fill_list = assignment.tolist(), fill.tolist()
    upper_list, lower_list, count_list = upper.tolist(), lower.tolist(), counts.tolist()
    for expert in range(num_experts):
        for replica_idx in range(count_list[expert]):
            slack_low = fill_list[expert][replica_idx] - lower_list[expert]
            if slack_low > 0:
                weights = [assignment_list[expert][rank][replica_idx] for rank in range(ranks)]
                released = _largest_remainder(slack_low, weights)
                for rank in range(ranks):
                    release[expert, rank, replica_idx] = min(released[rank], weights[rank])
            slack_high = upper_list[expert] - fill_list[expert][replica_idx]
            if slack_high > 0:
                granted = _largest_remainder(slack_high, demand_list[expert])
                for rank in range(ranks):
                    extra[expert, rank, replica_idx] = granted[rank]
    return release, extra


def _assign_rank_tokens(
    topk_ids: torch.Tensor,
    rank: int,
    tables: dict[str, torch.Tensor],
    instance_of_rank: torch.Tensor,
    ranks: int,
    ranks_per_node: int,
) -> torch.Tensor:
    assignment = tables["assignment"]
    replicas = tables["replicas"]
    width = replicas.shape[1]
    order = _visit_order(replicas, ranks, ranks_per_node)
    visited = torch.gather(assignment[:, rank], 1, order[rank])
    cumulative = torch.cumsum(visited, dim=1)
    replica_visit = torch.gather(replicas, 1, order[rank])
    physical = torch.full_like(topk_ids, -1, dtype=torch.int64)
    seen: dict[int, int] = {}
    ids = topk_ids.long()
    for token in range(ids.shape[0]):
        for choice in range(ids.shape[1]):
            expert = int(ids[token, choice])
            if expert < 0:
                continue
            ordinal = seen.get(expert, 0)
            seen[expert] = ordinal + 1
            segment = int((ordinal >= cumulative[expert]).sum())
            if segment >= width:
                raise RuntimeError("token ordinal exceeded the replica assignment")
            dest = int(replica_visit[expert, segment])
            if dest < 0:
                raise RuntimeError("routing selected an absent replica")
            physical[token, choice] = instance_of_rank[expert, dest]
    return physical


def _vacate_rank(
    topk_ids: torch.Tensor,
    physical: torch.Tensor,
    rank: int,
    ranks_per_node: int,
    slots_per_rank: int,
    tables: dict[str, torch.Tensor],
    instance_of_rank: torch.Tensor,
    release: torch.Tensor,
    extra: torch.Tensor,
) -> torch.Tensor:
    replicas = tables["replicas"]
    width = replicas.shape[1]
    replica_list = replicas.tolist()
    instance_list = instance_of_rank.tolist()
    release_list = release[:, rank].tolist()
    extra_list = extra[:, rank].tolist()
    ids = topk_ids.long().tolist()
    mapped = physical.tolist()
    home = rank // ranks_per_node
    topk = topk_ids.shape[1]
    for token in range(topk_ids.shape[0]):
        node_of = [mapped[token][choice] // slots_per_rank // ranks_per_node for choice in range(topk)]
        while True:
            remote: dict[int, list[int]] = {}
            for choice in range(topk):
                if ids[token][choice] < 0:
                    continue
                if node_of[choice] != home:
                    remote.setdefault(node_of[choice], []).append(choice)
            if not remote:
                break
            moved = False
            for node in sorted(remote, key=lambda item: (len(remote[item]), item)):
                targets = [home] + [other for other in remote if other != node]
                plan = []
                feasible = True
                for choice in remote[node]:
                    expert = ids[token][choice]
                    source_replica = next(
                        (
                            replica_idx
                            for replica_idx in range(width)
                            if replica_list[expert][replica_idx] >= 0
                            and instance_list[expert][replica_list[expert][replica_idx]] == mapped[token][choice]
                        ),
                        None,
                    )
                    if source_replica is None or release_list[expert][source_replica] <= 0:
                        feasible = False
                        break
                    dest_replica = None
                    for target in targets:
                        for replica_idx in range(width):
                            dest_rank = replica_list[expert][replica_idx]
                            if dest_rank < 0:
                                break
                            if dest_rank // ranks_per_node == target and extra_list[expert][replica_idx] > 0:
                                dest_replica = replica_idx
                                break
                        if dest_replica is not None:
                            break
                    if dest_replica is None:
                        feasible = False
                        break
                    plan.append((choice, expert, source_replica, dest_replica))
                if not feasible:
                    continue
                for choice, expert, source_replica, dest_replica in plan:
                    release_list[expert][source_replica] -= 1
                    extra_list[expert][source_replica] += 1
                    extra_list[expert][dest_replica] -= 1
                    release_list[expert][dest_replica] += 1
                    mapped[token][choice] = instance_list[expert][replica_list[expert][dest_replica]]
                    node_of[choice] = replica_list[expert][dest_replica] // ranks_per_node
                moved = True
                break
            if not moved:
                break
    return torch.tensor(mapped, dtype=torch.int64)


def map_local_tokens(
    topk_ids: torch.Tensor,
    demand: torch.Tensor,
    placement: Placement,
    rank: int,
    ranks_per_node: int,
    slots_per_rank: int,
    router_c: float,
) -> torch.Tensor:
    """Map one rank's logical top-k IDs to physical slots."""
    if topk_ids.ndim != 2:
        raise ValueError("topk_ids must be [tokens, topk]")
    ranks = int(demand.shape[0])
    if not 0 <= rank < ranks:
        raise ValueError("rank is outside the EP group")
    slack_num, slack_den = c_rational(router_c)
    instance_of_rank = instance_phys_of_rank(placement.l2p, placement.lcnts, slots_per_rank, ranks)
    tables = route_tables(demand.cpu(), instance_of_rank.cpu(), ranks_per_node, slack_num, slack_den)
    physical = _assign_rank_tokens(
        topk_ids.cpu(),
        rank,
        tables,
        instance_of_rank.cpu(),
        ranks,
        ranks_per_node,
    )
    release, extra = vacate_budgets(demand.cpu(), tables)
    physical = _vacate_rank(
        topk_ids.cpu(),
        physical,
        rank,
        ranks_per_node,
        slots_per_rank,
        tables,
        instance_of_rank.cpu(),
        release,
        extra,
    )
    valid = topk_ids.cpu().long() >= 0
    if bool(valid.any()):
        hosted = placement.p2l.cpu().long()[physical[valid]]
        if not bool(hosted.eq(topk_ids.cpu().long()[valid]).all()):
            raise RuntimeError("routing violated expert conservation")
    return physical.to(dtype=topk_ids.dtype, device=topk_ids.device)


def locality_fallback_map(
    topk_ids: torch.Tensor,
    logical_to_physical: torch.Tensor,
    replica_count: torch.Tensor,
    rank: int,
    ranks_per_node: int,
    slots_per_rank: int,
) -> torch.Tensor:
    """Prefer a local replica, then a same-node replica. Safe for graph capture."""
    ids = topk_ids.long()
    valid = (ids >= 0) & (ids < logical_to_physical.shape[0])
    safe_ids = ids.clamp(min=0, max=logical_to_physical.shape[0] - 1)
    mapping = logical_to_physical.long()
    counts = replica_count.long().clamp(min=1)
    width = mapping.shape[1]
    slots = mapping[safe_ids]
    replica_ids = torch.arange(width, device=ids.device)
    present = (replica_ids < counts[safe_ids].unsqueeze(-1)) & (slots >= 0)
    owner = torch.where(present, slots // slots_per_rank, torch.full_like(slots, -1))
    home_node = rank // ranks_per_node
    local = present & (owner == rank)
    same_node = present & ((owner // ranks_per_node) == home_node)
    # Prefer the first matching replica in each class, then any hosted replica.
    local_slot = torch.where(local, slots, torch.full_like(slots, torch.iinfo(torch.int64).max)).amin(-1)
    node_slot = torch.where(same_node, slots, torch.full_like(slots, torch.iinfo(torch.int64).max)).amin(-1)
    any_slot = torch.where(present, slots, torch.full_like(slots, torch.iinfo(torch.int64).max)).amin(-1)
    chosen = torch.where(local_slot < torch.iinfo(torch.int64).max, local_slot, node_slot)
    chosen = torch.where(chosen < torch.iinfo(torch.int64).max, chosen, any_slot)
    chosen = torch.where(valid & (chosen < torch.iinfo(torch.int64).max), chosen, torch.full_like(chosen, -1))
    return chosen.to(dtype=topk_ids.dtype)
