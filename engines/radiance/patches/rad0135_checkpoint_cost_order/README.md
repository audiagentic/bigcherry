# rad0135_checkpoint_cost_order

With the host KV tier on, a returning prefix of a hybrid model (NemoChonk) came back cold although its pages were in host RAM: the
checkpoint store, a fixed number of slots, evicted by age alone, so idle conversations lost their last snapshot first (RSC44).

A full store now evicts, after retention, the snapshot with the smallest recompute cost per unit of idle time. Idle conversations keep
their deepest snapshot, when it is costly, in the slots the running sessions do not need. The eviction also marks the dead-page sweep.

Each snapshot lists the keys of the snapshots below it on its chain, because conversations with one system prompt share the early
ones and the session index alone does not name them.

Tests in `tests/mem_test.cpp`. New: idle conversations at 48 slots, and a reserved snapshot is never taken. Changed: the agent
harness registers its running turns with the KV manager, as the scheduler does, and states each turn's length; the 8-slot bound drops
from 0.30 to 0.20 because the order made that store less bad; the pure least-recently-used test now asserts the cost order; the
emptied-session test needs more later sessions; a waiting conversation's costly snapshot now survives as two ladders.
