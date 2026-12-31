# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest

import torch

from vllm_ascend.distributed.eplb.zepp.placement import demand_histogram, solve_placement
from vllm_ascend.distributed.eplb.zepp.routing import (
    c_rational,
    demand_of,
    locality_fallback_map,
    map_local_tokens,
    route_bounds_per_expert,
)
from vllm_ascend.distributed.eplb.zepp.swap import decide_swaps, node_band, rank_loads


class TestZeppPlacement(unittest.TestCase):
    def test_hot_expert_gets_replicas_on_distinct_nodes(self):
        hist = torch.tensor(
            [
                [40, 1, 1, 1],
                [40, 1, 1, 1],
            ],
            dtype=torch.int64,
        )
        placement = solve_placement(hist, ranks_per_node=2, slots_per_rank=2, max_replicas=3)
        self.assertEqual(int(placement.p2l.numel()), 8)
        self.assertTrue(bool((placement.p2l >= 0).all()))
        self.assertGreaterEqual(int(placement.lcnts[0]), 2)
        hosts = (placement.p2l.view(4, 2) == 0).any(dim=1)
        nodes = {rank // 2 for rank, hosted in enumerate(hosts.tolist()) if hosted}
        self.assertEqual(nodes, {0, 1})

    def test_every_logical_expert_keeps_a_replica(self):
        hist = torch.ones(2, 6, dtype=torch.int64)
        placement = solve_placement(hist, ranks_per_node=2, slots_per_rank=2, max_replicas=3)
        self.assertTrue(bool((placement.lcnts >= 1).all()))
        self.assertEqual(int(placement.lcnts.sum()), 8)

    def test_demand_histogram_counts_nodes(self):
        topk = torch.tensor(
            [
                [[0, 1], [0, 2]],
                [[1, 1], [3, 0]],
            ]
        )
        hist = demand_histogram(topk, ranks_per_node=1, num_experts=4)
        torch.testing.assert_close(hist[0], torch.tensor([2, 1, 1, 0]))
        torch.testing.assert_close(hist[1], torch.tensor([1, 2, 0, 1]))


class TestZeppRouting(unittest.TestCase):
    def test_bounds_match_relaxed_fair_share(self):
        demand = torch.tensor([10, 0])
        replicas = torch.tensor([2, 1])
        upper, lower = route_bounds_per_expert(demand, replicas, 1, 4)
        self.assertEqual(int(upper[0]), 7)
        self.assertEqual(int(lower[0]), 3)

    def test_local_replica_is_preferred_within_slack(self):
        hist = torch.tensor([[8, 2], [8, 2]], dtype=torch.int64)
        placement = solve_placement(hist, ranks_per_node=2, slots_per_rank=2, max_replicas=3)
        topk = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]])
        local_demand = demand_of(topk, 2)[0]
        demand = local_demand.unsqueeze(0).repeat(4, 1)
        mapped = map_local_tokens(topk, demand, placement, rank=0, ranks_per_node=2, slots_per_rank=2, router_c=0.25)
        hosted = placement.p2l.long()[mapped.long()]
        torch.testing.assert_close(hosted, topk.long())
        local_hits = ((mapped // 2) == 0).sum()
        self.assertGreaterEqual(int(local_hits), 4)

    def test_invalid_ids_stay_unmapped(self):
        logical = torch.tensor([[0, 2], [1, -1]])
        counts = torch.tensor([1, 1])
        mapped = locality_fallback_map(logical, logical.new_tensor([[0], [1]]), counts, 0, 1, 2)
        self.assertEqual(int(mapped[0, 1]), -1)
        self.assertEqual(int(mapped[1, 1]), -1)
        self.assertEqual(int(mapped[0, 0]), 0)

    def test_router_c_must_be_dyadic(self):
        self.assertEqual(c_rational(0.25), (1, 4))
        with self.assertRaises(ValueError):
            c_rational(0.1)


class TestZeppSwap(unittest.TestCase):
    def test_in_band_node_does_not_swap(self):
        hist = torch.tensor([[4, 4, 4, 4]], dtype=torch.int64)
        placement = solve_placement(hist, ranks_per_node=2, slots_per_rank=2, max_replicas=2)
        swapped, rounds = decide_swaps(hist.sum(0), placement, ranks_per_node=2, slots_per_rank=2, slack=0.25)
        self.assertIsNone(swapped)
        self.assertEqual(rounds, 0)

    def test_out_of_band_node_swaps_inside_the_node(self):
        placement = solve_placement(
            torch.tensor([[1, 1, 1, 1]], dtype=torch.int64),
            ranks_per_node=2,
            slots_per_rank=2,
            max_replicas=2,
        )
        # Force a skewed map: rank 0 holds the two hottest experts.
        placement.p2l[:] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        placement.lcnts[:] = 1
        load = torch.tensor([50, 40, 1, 1])
        loads = rank_loads(load, placement, ranks=2, slots_per_rank=2)
        out, _ = node_band(loads, ranks_per_node=2, slack=0.25)
        self.assertTrue(bool(out[0]))
        swapped, rounds = decide_swaps(load, placement, ranks_per_node=2, slots_per_rank=2, slack=0.25)
        self.assertIsNotNone(swapped)
        self.assertGreater(rounds, 0)
        self.assertEqual(sorted(swapped.p2l.tolist()), [0, 1, 2, 3])
        new_loads = rank_loads(load, swapped, ranks=2, slots_per_rank=2)
        self.assertLess(int(new_loads.max()), int(loads.max()))
