# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Zepp-style expert placement, routing, and intra-node swap for Ascend EPLB."""

from vllm_ascend.distributed.eplb.zepp.placement import (
    Placement,
    demand_histogram,
    solve_placement,
)
from vllm_ascend.distributed.eplb.zepp.policy import ZeppEplbPolicy
from vllm_ascend.distributed.eplb.zepp.routing import (
    c_rational,
    map_local_tokens,
    route_bounds_per_expert,
)
from vllm_ascend.distributed.eplb.zepp.swap import decide_swaps, node_band

__all__ = [
    "Placement",
    "ZeppEplbPolicy",
    "c_rational",
    "decide_swaps",
    "demand_histogram",
    "map_local_tokens",
    "node_band",
    "route_bounds_per_expert",
    "solve_placement",
]
