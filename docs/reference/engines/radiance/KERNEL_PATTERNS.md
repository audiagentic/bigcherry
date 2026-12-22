# Kernel patterns

What we have learned about writing fast kernels, kept so the next one starts from it. The rules a library must follow are in
[KERNEL_LIBRARIES.md](KERNEL_LIBRARIES.md); this file is advice with its evidence. Plan: KSR07. Add a pattern only when a measurement or a proof backs
it, and name the plan item.

## Variants are compiled, not dispatched

- Tile count, data type, split width and chaining are template arguments; branches on them are `if constexpr`. Each variant gets its own register
  allocation and carries no dead code. No virtual call or function pointer in device code.
- Chaining is a policy argument (chained or unchained), so the unchained kernel pays nothing for it.
- Instantiate only what a row can launch: every instantiation costs build time and library size.
- A shared template states an operation. Each card implements it natively with its own data layout; a card without a body does not compile.

## Output bytes

- Partial sums from a split over K are f32 and their order changes the bytes. Combine them in a fixed order (ascending wave) and keep it across
  refactors.
- A new kernel is compared by bytes first. If only the f32 order differs, compare error against an exact reference; it must not be larger.

## Loads and latency

- Loads are asynchronous: request the next tile's operands before the current tile's matrix steps where the register budget allows.
- Load completions are counted in issue order, so waiting for a later load also waits for every earlier one. The order loads are issued in decides how
  soon the first matrix step can start.
- Kernels that do the same arithmetic can be scheduled very differently by the compiler and differ by tens of percent on narrow shapes, where there is
  about one wave per SIMD and time follows one wave's latency (GLM11, gfx1100). Read the assembly; do not infer the schedule from the source.
- Which load order wins for the int8 K-split tile is open (GLM11).

## Registers

- Set the waves-per-SIMD target from the measured register use, and check the resource records of every instantiation: no spill, no private segment.
- Look-ahead costs registers. Keeping a second copy of an operand can lose by lowering the wave count; measure both.

## Measuring

- Compare against a baseline built from the same tree without the change.
- One process per shape, and alternate which build runs first. With all shapes in one process, one shape's ratio moved from 25 % slower to 36 % faster
  when the shape list changed (GLM11, one 7900 XTX).
- Report per shape, not only the sum: a faster total can hide shapes that are slower in every round.
- A refactor that must not change a kernel is proven by comparing instructions and resource records, which needs no card.
