# Engine experiments from 54

[Earlier findings](2026-12-30-summary.md) · [Experiment index](../README.md) · [Backlog](../TODO.md)

All results below use standalone synthetic inputs. Times are specific to the operation and workload in the linked study.

## 54 · Predicting depth order during production

With all map writes and dependencies charged, the last vote helped on repeated sparse work. It was stale on all 24,576 groups when the input alternated. If receivers were available at production, a current vote recovered 23.31% against history on that sequence. A fixed eight-word layout beat both on random input. Regenerating this cheap procedural signal on demand won whenever the map could be omitted.

A fresh Vulkan inventory still exposed only one discrete adapter, the GTX 970. The second architecture comparison remains open.

[Method, controls and data](../experiments/hardware/predicted-layout/)

## 55 · Serving receivers as they arrive

Aligned bursts saved 17.69% against an equally batched direct control. Reordering shuffled bursts before sharing saved 16.48% including scatter. With unrelated tiles the same reordering cost 13.55% more. At 80 µs gaps limiting the wait cut packet p95 from 623.1 to 534.0 µs at a small cost to whole-stream time. The traffic is synthetic and the waits run on the host clock.

[Method, controls and data](../experiments/hardware/receiver-arrivals/)
