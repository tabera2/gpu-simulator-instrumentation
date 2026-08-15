#!/usr/bin/env python3
"""Diff a simulation trace against a golden reference.

The check this provides: any change to the simulator that alters what a kernel
executes will fail loudly, on the first differing instruction, with context.

What belongs in a trace
-----------------------
Everything that is a deterministic function of the program: the PC, the opcode,
the active mask, and the values written.

What must NOT go in a trace: anything that varies between runs for reasons
unrelated to correctness. Wall-clock timestamps, addresses of host allocations,
iteration order over an unordered container. Including any of those produces a
trace that differs every run, the diff fails constantly, and within a week
someone regenerates the golden file to make it pass — which silently discards
the entire check.

Cycle counts are deliberately EXCLUDED even though they are deterministic.
Timing is a model that is expected to be refined; a trace that includes cycles
fails on every legitimate timing improvement, which trains people to
regenerate goldens reflexively. Functional behaviour changes rarely and should
be interrogated when it does. Those are different review standards, so they
live in different files.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class TraceLine:
    index: int
    pc: int
    op: str
    mask: str
    writes: str

    @classmethod
    def parse(cls, index: int, raw: str) -> "TraceLine":
        pc, op, mask, writes = raw.rstrip("\n").split("\t")
        return cls(index=index, pc=int(pc), op=op, mask=mask, writes=writes)

    def differs_from(self, other: "TraceLine") -> str | None:
        """Return a description of the FIRST field that differs, or None.

        Reporting one field rather than the whole line is deliberate: the
        field that changed usually names the subsystem responsible. A mask
        difference points at control flow, a writes difference at the ALU or
        memory path, a pc difference at branch handling.
        """
        if self.pc != other.pc:
            return f"pc {self.pc} != {other.pc}"
        if self.op != other.op:
            return f"op {self.op} != {other.op}"
        if self.mask != other.mask:
            return f"active mask {self.mask} != {other.mask}"
        if self.writes != other.writes:
            return f"writes {self.writes} != {other.writes}"
        return None


def load(path: str) -> list[TraceLine]:
    with open(path) as f:
        return [TraceLine.parse(i, line) for i, line in enumerate(f) if line.strip()]


def diff(golden_path: str, actual_path: str, context: int = 3) -> int:
    golden = load(golden_path)
    actual = load(actual_path)

    for i in range(min(len(golden), len(actual))):
        reason = golden[i].differs_from(actual[i])
        if reason is None:
            continue

        # Print the preceding instructions. A divergence is almost never
        # explicable from the differing line alone — the cause is upstream,
        # typically a branch or a load a few instructions earlier.
        print(f"TRACE DIVERGENCE at instruction {i}: {reason}\n")
        print("  context (golden):")
        for j in range(max(0, i - context), i + 1):
            marker = ">>" if j == i else "  "
            g = golden[j]
            print(f"  {marker} [{j}] pc={g.pc} {g.op} mask={g.mask} {g.writes}")
        print("\n  actual at divergence:")
        a = actual[i]
        print(f"     [{i}] pc={a.pc} {a.op} mask={a.mask} {a.writes}")
        return 1

    if len(golden) != len(actual):
        print(
            f"TRACE LENGTH MISMATCH: golden has {len(golden)} instructions, "
            f"actual has {len(actual)}"
        )
        # A length mismatch with no field divergence means one run exited
        # early or looped longer — usually a branch condition, not an ALU bug.
        return 1

    print(f"trace matches golden ({len(golden)} instructions)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("golden")
    ap.add_argument("actual")
    ap.add_argument("--context", type=int, default=3)
    args = ap.parse_args()
    return diff(args.golden, args.actual, args.context)


if __name__ == "__main__":
    sys.exit(main())
