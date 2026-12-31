# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Runtime hooks that apply Zepp routing on the Ascend EPLB data plane."""

from __future__ import annotations

import torch
import torch.distributed as dist
from vllm.distributed import get_ep_group
from vllm.logger import logger

from vllm_ascend.distributed.eplb.zepp.placement import placement_from_physical_map
from vllm_ascend.distributed.eplb.zepp.routing import demand_of, locality_fallback_map, map_local_tokens

_ZEPP_RUNTIME: dict[str, float | bool | int] | None = None


def configure_zepp_runtime(*, enabled: bool, router_c: float, ranks_per_node: int | None = None) -> None:
    """Publish the process-wide Zepp routing knobs used by the MoE router."""
    global _ZEPP_RUNTIME
    _ZEPP_RUNTIME = {
        "enabled": enabled,
        "router_c": float(router_c),
        "ranks_per_node": 0 if ranks_per_node is None else int(ranks_per_node),
    }


def zepp_routing_enabled() -> bool:
    return bool(_ZEPP_RUNTIME and _ZEPP_RUNTIME["enabled"])


def _stream_capturing(device: torch.device) -> bool:
    if device.type == "cpu":
        return False
    accelerator = getattr(torch, "npu", None) if device.type == "npu" else getattr(torch, "cuda", None)
    checker = getattr(accelerator, "is_current_stream_capturing", None)
    return bool(checker()) if callable(checker) else False


def infer_ranks_per_node(ep_size: int) -> int:
    configured = 0 if _ZEPP_RUNTIME is None else int(_ZEPP_RUNTIME["ranks_per_node"])
    if configured > 0 and ep_size % configured == 0:
        return configured
    try:
        from vllm.config import get_current_vllm_config

        local_world_size = int(get_current_vllm_config().parallel_config.local_world_size)
    except Exception:
        local_world_size = ep_size
    if local_world_size > 0 and ep_size % local_world_size == 0:
        return local_world_size
    return ep_size


def _gather_demand(local_demand: torch.Tensor) -> torch.Tensor:
    ep_group = get_ep_group()
    if ep_group.world_size == 1 or not dist.is_initialized():
        return local_demand.unsqueeze(0)
    gathered = torch.empty(
        ep_group.world_size,
        local_demand.numel(),
        dtype=local_demand.dtype,
        device=local_demand.device,
    )
    dist.all_gather_into_tensor(gathered, local_demand.contiguous(), group=ep_group.device_group)
    return gathered


def map_topk_with_zepp(
    topk_ids: torch.Tensor,
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    physical_to_logical_map: torch.Tensor | None = None,
    slots_per_rank: int | None = None,
) -> torch.Tensor:
    """Map logical IDs with Zepp locality routing, or a graph-safe fallback."""
    if _ZEPP_RUNTIME is None or not _ZEPP_RUNTIME["enabled"]:
        raise RuntimeError("Zepp routing is not enabled")
    if topk_ids.numel() == 0:
        return topk_ids
    ep_group = get_ep_group()
    rank = ep_group.rank_in_group
    ranks = ep_group.world_size
    ranks_per_node = infer_ranks_per_node(ranks)
    num_experts = int(logical_replica_count.numel())
    if slots_per_rank is None:
        if physical_to_logical_map is not None:
            slots_per_rank = int(physical_to_logical_map.numel() // ranks)
        else:
            valid_slots = logical_to_physical_map[logical_to_physical_map >= 0]
            slots_per_rank = int(valid_slots.max().item()) // ranks + 1 if valid_slots.numel() else 1

    if _stream_capturing(topk_ids.device):
        return locality_fallback_map(
            topk_ids,
            logical_to_physical_map,
            logical_replica_count,
            rank,
            ranks_per_node,
            slots_per_rank,
        )

    local_demand = demand_of(topk_ids, num_experts)[0]
    try:
        demand = _gather_demand(local_demand.to(dtype=torch.int64))
        if physical_to_logical_map is None:
            physical_to_logical_map = _physical_map_from_logical(logical_to_physical_map, ranks * slots_per_rank)
        placement = placement_from_physical_map(physical_to_logical_map.cpu(), num_experts, ranks)
        return map_local_tokens(
            topk_ids,
            demand.cpu(),
            placement,
            rank,
            ranks_per_node,
            slots_per_rank,
            float(_ZEPP_RUNTIME["router_c"]),
        )
    except Exception as error:
        logger.warning_once("Zepp routing fell back to locality mapping: %s", error)
        return locality_fallback_map(
            topk_ids,
            logical_to_physical_map,
            logical_replica_count,
            rank,
            ranks_per_node,
            slots_per_rank,
        )


def _physical_map_from_logical(logical_to_physical_map: torch.Tensor, num_physical: int) -> torch.Tensor:
    physical = torch.full((num_physical,), -1, dtype=torch.int64)
    mapping = logical_to_physical_map.cpu().long()
    for expert in range(mapping.shape[0]):
        for replica in range(mapping.shape[1]):
            slot = int(mapping[expert, replica])
            if slot >= 0:
                physical[slot] = expert
    return physical
