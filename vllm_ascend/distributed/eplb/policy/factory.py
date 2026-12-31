# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.distributed.eplb.policy import AbstractEplbPolicy, DefaultEplbPolicy

from vllm_ascend.ascend_config import StairConfig, ZeppConfig
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy
from vllm_ascend.distributed.eplb.zepp.policy import ZeppEplbPolicy
from vllm_ascend.distributed.eplb.zepp.runtime import configure_zepp_runtime


def create_eplb_policy(
    policy: str,
    stair_config: StairConfig,
    zepp_config: ZeppConfig | None = None,
) -> AbstractEplbPolicy:
    """Create the configured Ascend EPLB policy."""
    zepp_config = zepp_config or ZeppConfig()
    configure_zepp_runtime(
        enabled=policy == "zepp",
        router_c=zepp_config.router_c,
        ranks_per_node=zepp_config.ranks_per_node or None,
    )
    if policy == "default":
        return DefaultEplbPolicy()
    if policy == "stair":
        return StairEplbPolicy(stair_config)
    if policy == "zepp":
        return ZeppEplbPolicy(zepp_config)
    raise ValueError(f"Unsupported EPLB policy: {policy!r}")
