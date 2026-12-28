# Run Radiance Host Link

> **2026-12-22 (AEDT):** Plan parked: HL02 is deferred, so no item is open. Resume when VTP38 or ENG01 shows a transfer-bound cost of at least 0.3 ms a layer.

## Ownership and next tests (reconciled 2026-11-30)

1. **[HL01](HL01.md) — completed diagnosis:** verbose PCIe/IOMMU checks and physical XTX slot swap proved the halving follows the first PEG x8 root port, not a card/VBIOS. CPU-internal arbitration is supported; the particular coherent-snoop stage remains a hypothesis. No PCIe configuration fix is identified.
2. **[HL02](../../active/run-radiance-host-link/HL02.md) — single laboratory experiment owner:** contended coherent/non-coherent mailbox test first, then true concurrent CPU push to one versus all three GPUs (320 KiB–10 MiB while GPUs publish partials), and R9700/full-size DMA-BUF live qualification. GPU-pull recovery, victim CPU BAR bypass and primary GPU write-only trigger are distinct controls.
3. **[VTP38](../../active/run-dense-27b-virtual-tp/VTP38.md) — production TP3 transport:** generic per-rank receive methods and optional ordered CPU reduction. Its reference is the improved VTP36 rad0032/rad0033 GPU candidate, not the earlier ~4 ms rad0031 baseline. No host-reduced TP3 inference gain has been measured.
4. **[RAD40](../patching-radiance-rdna3/RAD40.md) — superseded:** retained historical transfer-physics/activation/chunk data; every remaining transfer-method/all-pair experiment moves to HL02. **[RAD50](../patching-radiance-rdna3/RAD50.md) — superseded into HL02:** reusable DMA-BUF CPU-write, pre-armed GPU visibility, generation and crash/lifetime safety proof. Later R9700 DMA-BUF successes and the gfx11 `wall_clock64()` watchdog correction are preserved.
5. **Deferred:** [HL03](../../active/run-radiance-host-link/HL03.md), [HL05](../../active/run-radiance-host-link/HL05.md), [RAD51](../../active/patching-radiance-rdna3/RAD51.md). Reopen only after HL02 safety (former RAD50) and measured exposed benefit in the relevant consumer. RAD42 remains completed; VTP38 remains active.
6. **[HL04](HL04.md) — completed:** ~0.1–0.2 ms exposed CPU combine, no MoE result-push integration. This is *not* a TP3 host-reduce NO-GO.

Historical results and exact source references: [2026-11-13 slot swap, RAD50 and VTP36 candidate receipts](../../../evidence/2026-11-13-hl02-vtp38-consolidation/README.md). See also [Flash-Next execution status](../../../archive/planning/FLASHNEXT_EXECUTION_STATUS.md); preserve original raw lab logs and pending experiments under their separate owners.
