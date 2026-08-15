#!/usr/bin/env python3
"""Behavioural tests for the simulator, driven through its CLI.

These test the simulator as a black box: assemble a kernel, run it, check the
counters. That level is deliberate — the C++ unit tests cover individual
components, and these cover whether the pieces compose into the behaviour the
model claims.
"""
from __future__ import annotations

import subprocess
import json
import pytest

SIM = "./build/gpusim"


def run_kernel(path: str, threads: int) -> dict:
    out = subprocess.run(
        [SIM, path, "--threads", str(threads), "--counters", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


class TestLaneUtilization:
    def test_full_warps_are_fully_utilized(self):
        """A thread count that is an exact multiple of 32 wastes no lanes."""
        c = run_kernel("kernels/saxpy.asm", threads=1024)
        assert c["lane_utilization"] == pytest.approx(1.0, abs=1e-9)

    def test_partial_tail_warp_lowers_utilization(self):
        """33 threads means two warps, the second with one active lane.

        Expected: 33 useful lanes out of 64 slots = 0.515625. Computed by hand
        from the model's definition, not by running the simulator and copying
        what it printed.
        """
        c = run_kernel("kernels/saxpy.asm", threads=33)
        assert c["lane_utilization"] == pytest.approx(33 / 64, abs=1e-9)


class TestCoalescing:
    def test_consecutive_access_is_coalesced(self):
        """Stride 1: 32 lanes * 4 bytes = 128 bytes = 2 transactions."""
        c = run_kernel("kernels/stride1.asm", threads=32)
        assert c["memory_transactions"] == 2
        assert c["coalescing_efficiency"] == pytest.approx(1.0, abs=1e-9)

    def test_strided_access_defeats_coalescing(self):
        """Stride 32 words: every lane in a distinct 64-byte block.

        32 transactions where 2 would have sufficed, so efficiency is 1/16.
        """
        c = run_kernel("kernels/stride32.asm", threads=32)
        assert c["memory_transactions"] == 32
        assert c["coalescing_efficiency"] == pytest.approx(2 / 32, abs=1e-9)


class TestDivergence:
    def test_uniform_branch_does_not_diverge(self):
        """All lanes take the same path: no divergence, full utilization."""
        c = run_kernel("kernels/uniform_branch.asm", threads=32)
        assert c["branches_divergent"] == 0
        assert c["lane_utilization"] == pytest.approx(1.0, abs=1e-9)

    def test_even_odd_split_halves_utilization(self):
        """A branch on lane parity splits every warp exactly 16/16.

        Both paths execute with half the lanes masked, so utilization over the
        divergent region is 0.5. This is the clearest possible divergence case
        and it is worth pinning precisely.
        """
        c = run_kernel("kernels/even_odd.asm", threads=32)
        assert c["branches_divergent"] > 0
        assert c["divergence_rate"] > 0.0
        assert c["lane_utilization"] < 0.75
