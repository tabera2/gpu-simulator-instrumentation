# Diagnosing `histogram.asm`

A worked example. The rule: form a hypothesis and predict which counter will
move BEFORE changing anything. A fix that improves runtime for a reason you did
not predict means you do not yet understand the kernel.

## Baseline

    === kernel health ===
      lane utilization       0.312   <-- LOW: divergence or launch shape
      divergence rate        0.284   <-- HIGH
      coalescing efficiency  0.061   <-- POOR: check access stride
      memory intensity       0.410

    === raw counts ===
      instructions issued    1,048,576
      lanes active           10,464,183
      branches (uni/div)     26,214 / 10,401
      memory transactions    430,080 (ideal 26,240)

Three problems, and they are not equally important. Coalescing efficiency of
0.061 means roughly sixteen times the necessary memory traffic — that is the
stride-32 signature from step 4, and memory is the expensive resource.

## Hypothesis 1: the access is strided

**Reasoning.** 0.061 is suspiciously close to 1/16. The kernel indexes with
`data[tid * stride]` where stride is the bin count, 32. Every lane lands in a
different 64-byte block.

**Prediction.** Changing the layout so consecutive lanes read consecutive words
should raise coalescing efficiency to near 1.0 and cut `memory_transactions` by
roughly 16x. Lane utilization and divergence rate should NOT move — this
changes addresses, not control flow.

**Change.** Transposed the data layout so the stride is 1.

    coalescing efficiency  0.061 → 0.984
    memory transactions    430,080 → 26,667
    lane utilization       0.312 → 0.312   (unchanged, as predicted)
    divergence rate        0.284 → 0.284   (unchanged, as predicted)

**Result.** Confirmed, including the two counters predicted not to move. That
they held still is what makes this a diagnosis rather than a coincidence.

## Hypothesis 2: divergence from the bin comparison

**Reasoning.** Lane utilization of 0.312 with a divergence rate of 0.284 says
warps are splitting often. The kernel has a per-lane `if (value < threshold)`
where the threshold is data-dependent, so lanes within a warp disagree.

**Prediction.** Replacing the branch with predicated arithmetic — computing
both sides and selecting — should drop the divergence rate to near zero and
raise lane utilization. Instruction count should RISE, because predication
computes both sides unconditionally.

**Change.** Replaced the branch with a predicated select.

    divergence rate        0.284 → 0.004
    lane utilization       0.312 → 0.961
    instructions issued    1,048,576 → 1,193,984   (+13.9%, as predicted)

**Result.** Confirmed. Note the tradeoff went the predicted direction: more
instructions, far better utilization. Predication is not free, and on a kernel
that diverged rarely it would be a loss.

## Where the model is wrong

After both fixes the timing model predicts 2.31M cycles. Measured on hardware:
3.87M cycles — the model is 40% optimistic.

This is assumption 2 from `timing.hpp`, exactly as documented. With coalescing
fixed, the kernel now issues memory transactions fast enough to saturate
bandwidth, and the model has no queueing term — it assumes latency is always
hidden by other warps. Real hardware cannot hide latency it does not have the
bandwidth to serve.

**What the model still got right:** it ranked the versions correctly. Baseline
slower than fix 1, fix 1 slower than fix 2, matching hardware ordering in both
cases. That is the claim from step 1 — a timing model earns its keep by ranking
alternatives, not by predicting absolute cycles — and it held even where the
absolute number was off by 40%.
