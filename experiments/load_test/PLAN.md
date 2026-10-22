# Load-ratio sweep: experiment plan (written 2026-10-22, before the full sweep was run)

## Question
How do path-selection algorithms behave as the load on the contended core links grows
from well below to well above capacity? Does an algorithm's ranking depend on that ratio?

## Load ratio
load ratio = peak offered load on the most contended link under a greedy herd / that link's capacity.
Peak offered load = 8 GEANT-sourced flows x 12 Mbit/s = 96 Mbit/s (1 packet/ms x 1500 B per flow).
Core NREN<->NREN links are set to 96 / load ratio Mbit/s; all other links are unchanged.

| load ratio | core capacity | role |
|---|---|---|
| 0.5 | 192 Mbit/s | control: no congestion expected |
| 0.75 | 128 Mbit/s | control: no congestion expected |
| 1.0 | 96 Mbit/s | borderline |
| 1.25 | 77 Mbit/s | congested if herding |
| 1.5 | 64 Mbit/s | congested if herding |

The list is fixed in `settings.json` and is not to be extended or pruned after seeing results.
Controls (load ratio < 1) are reported even if all algorithms tie.

## Scale-down statement (for the paper)
Simulated flows are scaled-down aggregates; the experiment keeps the load-to-capacity ratio and
the number of competing hosts. Real SCIERA core links are 10 Gbit/s. Buffer sizes and time scales
differ from a 10 Gbit/s network; the emulation step is where real capacities are used.

## Setup
- Scenario: thundering_herd with every flow lasting until ~58 s (`thundering_herd_long.json`).
- Traffic: constant bit rate (no congestion control) -- a known limitation.
- Algorithms: lowest_latency, round_robin, random, sapex (current code, patched build).
- Seeds: 1..10 per (algorithm, load ratio). 
- Metrics: loss %, mean and p99 latency, path switches, share of packets on the GEANT->Internet2 link.
- Git commit and config are recorded in `out/sweep_meta.json`.

## Known weaknesses of the current metrics (not yet fixed)
- Path-switch counts may include switches after flows finish (suspected, unverified).
- "sapex" here shares one algorithm instance across all hosts, so it can act as a central controller.
