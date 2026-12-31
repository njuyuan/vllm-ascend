# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Band-triggered intra-node expert swap adapted from Zepp.

A node is out of band when its heaviest rank exceeds ``(1 + C)`` times the
node mean of the fair-share rank loads. Out-of-band nodes pair the heaviest
and lightest ranks and exchange the slot pair that most reduces the pair
maximum. Swaps stay inside a node, so node-level expert coverage is kept.
"""

from __future__ import annotations

import numpy as np
import torch

from vllm_ascend.distributed.eplb.zepp.placement import Placement, rebuild_l2p

SWAP_MAX_MOVES = 8
SWAP_PAIR_MOVES = 1


def rank_loads(load: torch.Tensor, placement: Placement, ranks: int, slots_per_rank: int) -> torch.Tensor:
    """Fair-share compute load of each rank under the current placement."""
    mapping = placement.p2l.long()
    valid = mapping >= 0
    experts = mapping.clamp(min=0)
    counts = placement.lcnts.long().clamp(min=1)
    share = torch.where(valid, load.long()[experts] // counts[experts], torch.zeros_like(experts))
    return share.view(ranks, slots_per_rank).sum(1)


def node_band(rank_load: torch.Tensor | np.ndarray, ranks_per_node: int, slack: float) -> tuple[np.ndarray, np.ndarray]:
    """Return per-node out-of-band flags and max/mean ratios."""
    loads = np.asarray(rank_load, dtype=np.int64).reshape(-1, ranks_per_node)
    total = loads.sum(1)
    peak = loads.max(1)
    out = peak.astype(np.float64) * ranks_per_node > (1.0 + slack) * total.astype(np.float64)
    ratio = np.where(total > 0, peak * ranks_per_node / np.maximum(total, 1), 1.0)
    return out, ratio


def _swap_round(
    mapping: np.ndarray,
    load: np.ndarray,
    counts: np.ndarray,
    ranks_per_node: int,
    slots_per_rank: int,
    slot_weight: np.ndarray,
    rank_load: np.ndarray,
    per_pair: int,
    slack: float,
) -> list[tuple[int, int, int, int, int, int]]:
    ranks = mapping.shape[0] // slots_per_rank
    num_nodes = ranks // ranks_per_node
    num_experts = load.shape[0]
    node_loads = rank_load.reshape(num_nodes, ranks_per_node)
    key = (-node_loads) * ranks_per_node + np.arange(ranks_per_node)[None, :]
    order = np.argsort(key, axis=1, kind="stable")
    pairs = ranks_per_node // 2
    heavy = (np.arange(num_nodes)[:, None] * ranks_per_node + order[:, :pairs]).reshape(-1)
    light = (np.arange(num_nodes)[:, None] * ranks_per_node + order[:, ranks_per_node - 1 : ranks_per_node - 1 - pairs : -1]).reshape(
        -1
    )
    pair_count = heavy.shape[0]
    heavy_load, light_load = rank_load[heavy], rank_load[light]
    pair_ok = heavy_load - light_load > 1
    node_out, _ = node_band(rank_load, ranks_per_node, slack)
    pair_ok &= node_out[heavy // ranks_per_node]
    heavy_slots = heavy[:, None] * slots_per_rank + np.arange(slots_per_rank)[None, :]
    light_slots = light[:, None] * slots_per_rank + np.arange(slots_per_rank)[None, :]
    heavy_experts, light_experts = mapping[heavy_slots], mapping[light_slots]
    heavy_valid, light_valid = heavy_experts >= 0, light_experts >= 0
    heavy_weight, light_weight = slot_weight[heavy_slots], slot_weight[light_slots]
    big = np.int64(1) << 60
    heavy_order = np.lexsort((np.where(heavy_valid, heavy_experts, big), np.where(heavy_valid, -heavy_weight, big)), axis=1)
    light_order = np.lexsort((np.where(light_valid, light_experts, big), np.where(light_valid, light_weight, big)), axis=1)
    topk = min(8, slots_per_rank)
    pair_index = np.arange(pair_count)[:, None]
    heavy_top, light_top = heavy_slots[pair_index, heavy_order[:, :topk]], light_slots[pair_index, light_order[:, :topk]]
    heavy_ids, light_ids = mapping[heavy_top], mapping[light_top]
    heavy_ok, light_ok = heavy_ids >= 0, light_ids >= 0
    heavy_w, light_w = slot_weight[heavy_top], slot_weight[light_top]
    heavy_on_light = (heavy_ids[:, :, None] == light_experts[:, None, :]).any(-1)
    light_on_heavy = (light_ids[:, :, None] == heavy_experts[:, None, :]).any(-1)
    new_max = np.maximum(
        heavy_load[:, None, None] - heavy_w[:, :, None] + light_w[:, None, :],
        light_load[:, None, None] - light_w[:, None, :] + heavy_w[:, :, None],
    )
    gain = np.maximum(heavy_load, light_load)[:, None, None] - new_max
    ok = (
        heavy_ok[:, :, None]
        & light_ok[:, None, :]
        & ~heavy_on_light[:, :, None]
        & ~light_on_heavy[:, None, :]
        & (heavy_ids[:, :, None] != light_ids[:, None, :])
        & (heavy_w[:, :, None] > light_w[:, None, :])
        & pair_ok[:, None, None]
        & (gain >= 1)
    )
    tie = heavy_ids[:, :, None] * num_experts + light_ids[:, None, :]
    selected = np.where(ok, gain * (num_experts * num_experts + 1) - tie, -big)
    flat = selected.reshape(pair_count, -1)
    best = flat.argmax(1)
    has = flat[np.arange(pair_count), best] > -big
    heavy_pick, light_pick = best // topk, best % topk
    swaps: list[tuple[int, int, int, int, int, int]] = []

    def _record(active: np.ndarray, heavy_idx: np.ndarray, light_idx: np.ndarray) -> None:
        for pair in np.nonzero(active)[0]:
            swaps.append(
                (
                    int(heavy[pair]),
                    int(heavy_top[pair, heavy_idx[pair]]),
                    int(heavy_ids[pair, heavy_idx[pair]]),
                    int(light[pair]),
                    int(light_top[pair, light_idx[pair]]),
                    int(light_ids[pair, light_idx[pair]]),
                )
            )

    _record(has, heavy_pick, light_pick)
    heavy_load, light_load = heavy_load.copy(), light_load.copy()
    working = rank_load.copy()
    for _ in range(1, per_pair):
        if not has.any():
            break
        active = np.nonzero(has)[0]
        delta = heavy_w[active, heavy_pick[active]] - light_w[active, light_pick[active]]
        heavy_load[active] -= delta
        light_load[active] += delta
        ok[active, heavy_pick[active], :] = False
        ok[active, :, light_pick[active]] = False
        working[heavy[active]] = heavy_load[active]
        working[light[active]] = light_load[active]
        node_out, _ = node_band(working, ranks_per_node, slack)
        ok &= node_out[heavy // ranks_per_node][:, None, None]
        new_max = np.maximum(
            heavy_load[:, None, None] - heavy_w[:, :, None] + light_w[:, None, :],
            light_load[:, None, None] - light_w[:, None, :] + heavy_w[:, :, None],
        )
        gain = np.maximum(heavy_load, light_load)[:, None, None] - new_max
        selected = np.where(ok & (gain >= 1), gain * (num_experts * num_experts + 1) - tie, -big)
        flat = selected.reshape(pair_count, -1)
        best = flat.argmax(1)
        has = flat[np.arange(pair_count), best] > -big
        heavy_pick, light_pick = best // topk, best % topk
        _record(has, heavy_pick, light_pick)
    return swaps


def decide_swaps(
    load: torch.Tensor,
    placement: Placement,
    ranks_per_node: int,
    slots_per_rank: int,
    slack: float,
    cap: int = SWAP_MAX_MOVES,
    per_pair: int = SWAP_PAIR_MOVES,
    max_rounds: int = 32,
) -> tuple[Placement | None, int]:
    """Return a swapped placement, or ``None`` when every node is in band."""
    ranks = placement.p2l.numel() // slots_per_rank
    current = np.asarray(placement.p2l.cpu().numpy(), dtype=np.int64)
    loads = np.asarray(load.cpu().numpy(), dtype=np.int64)
    counts = np.maximum(np.asarray(placement.lcnts.cpu().numpy(), dtype=np.int64), 1)
    valid = current >= 0
    experts = np.where(valid, current, 0)
    slot_weight = np.where(valid, loads[experts] // counts[experts], 0)
    rank_load = slot_weight.reshape(ranks, slots_per_rank).sum(1)
    if not node_band(rank_load, ranks_per_node, slack)[0].any():
        return None, 0
    original = current.copy()
    rounds = 0
    for _ in range(max_rounds):
        swaps = _swap_round(current, loads, counts, ranks_per_node, slots_per_rank, slot_weight, rank_load, per_pair, slack)
        if not swaps:
            break
        nxt = current.copy()
        for _, heavy_slot, heavy_expert, _, light_slot, light_expert in swaps:
            nxt[heavy_slot] = light_expert
            nxt[light_slot] = heavy_expert
        moved = int((nxt != original).reshape(ranks, slots_per_rank).sum(1).max())
        if moved > cap:
            if per_pair > 1:
                swaps = _swap_round(
                    current, loads, counts, ranks_per_node, slots_per_rank, slot_weight, rank_load, 1, slack
                )
                if not swaps:
                    break
                nxt = current.copy()
                for _, heavy_slot, heavy_expert, _, light_slot, light_expert in swaps:
                    nxt[heavy_slot] = light_expert
                    nxt[light_slot] = heavy_expert
                if int((nxt != original).reshape(ranks, slots_per_rank).sum(1).max()) > cap:
                    break
            else:
                break
        current = nxt
        rounds += 1
        for _, heavy_slot, _, _, light_slot, _ in swaps:
            for slot in (heavy_slot, light_slot):
                expert = current[slot]
                weight = loads[expert] // counts[expert] if expert >= 0 else 0
                rank_load[slot // slots_per_rank] += weight - slot_weight[slot]
                slot_weight[slot] = weight
    if rounds == 0:
        return None, 0
    p2l = torch.from_numpy(current.astype(np.int32))
    num_experts = int(load.numel())
    lcnts = torch.bincount(p2l.long().clamp(min=0), minlength=num_experts).to(torch.int32)
    # Replica counts stay invariant under intra-node swaps of hosted experts.
    lcnts = placement.lcnts.clone()
    return Placement(p2l, rebuild_l2p(p2l, num_experts, ranks), lcnts, dict(placement.stats)), rounds
