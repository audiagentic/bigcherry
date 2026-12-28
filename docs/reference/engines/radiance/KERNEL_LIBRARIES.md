# Kernel library rules

The owner's rules for every kernel library BigCherry builds or changes. A change that breaks one is not merged.
One exception stands: the units that already used compatibility headers on 28 December 2026 keep them (owner).
[GLM11](../../../planning/active/run-glimmer-tp3/GLM11.md) lists them with the reason for each. No unit is added to that list.

## Rules

1. **One card per library.** A built library carries device code for one card generation.
2. **Share source, not binaries, and share it honestly.** Shared source is one kernel source with a native path for each card, chosen at
   compile time. Not allowed: headers that imitate another card's instructions, forced includes, wrapper units that compile another
   card's text through them, and copies.
3. **Override libraries are thin.** A `-bc` library holds only rows upstream lacks, or rows with a measured win. It may include
   upstream's source for its own card; it never copies it. Upstream's library stays behind it as the fallback.
4. **Prefer an override to a patch.** Upstream's libraries are patched only where a row in our library cannot do the job; the patch
   says why.
5. **Kernels only.** A kernel library holds kernels and the host code they cannot work without (layouts, constraints, declarations,
   scratch sizes). No serving or helper policy, settings parsing, measurement, recording or lab features; no test kernels in a shipped
   binary.
6. **One direction of dependency.** Serving and the helper use a library through the kernel ABI. A library includes nothing from
   serving, the helper or another library's directory. Code two libraries need lives in one shared kernel directory.
   The worker relies on the W4 launcher defaults. Card libraries expose no helper settings setter or getter.
7. **No model in selection or naming.** Rows are chosen by operation, geometry, data type and card. Files and rows are named for what
   they compute, not for the model that first needed it.
8. **Nothing unreachable.** A row that no production, test or local serving layout and no helper uses leaves the shipped libraries: to the
   experimental library of its card (rule 11) if it is likely to be used, otherwise record its restore point
   in [Removed kernels](REMOVED_KERNELS.md) in the PR that deletes it. A PR that adds a row to a shipped library names the layout or
   helper that uses it.
9. **No regression.** Output byte-identical, or error against an exact reference no larger than before; no added spill, private or
   group-segment use; no slower on any serving row (unit harness); the kernel chosen per operation and rank unchanged except as the
   change states, for every shipped and served config.
10. **Design before code.** The plan item holds design, pseudocode, the smallest disproving test and the stop rule first.
11. **Experiments have their own library.** A kernel that is not proven lives in the experimental library of its card, never in a shipped
    library or a release. It is moved, not copied, and leaves on promotion or rejection. Each row names its plan item (KSR11).
    To test one: `bigcherry experimental-home prepare --layout FILE` makes a runtime home that holds the library, writes
    the layout twice (both with `debug-graph`, one with the library first; not for a layout with helpers) and prints the commands that list every
    rank's declared graph; `experimental-home check --row NAME` refuses the run when
    anything but that row changed. Time nothing before the check passes. The check reads engine ranks only; for a helper
    card (`--helper-card`), the kernel trace shows which row ran.
    The engine-wide selection table at the end of a listing names whichever rank asked first, so it can differ between
    two runs of the same layout; `check` compares the per-rank graphs.

Also in force: no legacy paths, aliases or fallback shims; retired patches are archived unchanged; no hand-picked constants.

## The list a layout loads

A layout that states no `server.kernels` gets one from [archs.yaml](../../../../engines/radiance/archs.yaml): the exchange
library of each card type (two or more ranks), each card type's `engine-plugins` in rank order, the mailbox libraries (helpers),
then `libref`. A rank passes over a library without code for its card. The engine prints the composed list when it takes it.

`python -m bigcherry.analysis.kernel_lists <build>/radiance_home` (run by the Radiance build in CI) holds the composed list
against the remaining explicit release lists. It checks provider availability and compares ordered rows per card, operation
and domain. The layouts in `kernel_lists_keep.txt` keep explicit lists because composition would add fallback rows.
The Flash-Next TP2 BF16/I8 experiment keeps `libr3d-exp`, which release builds omit.

Layouts that rely on composition require Radiance 2130.7.0 or later. Earlier launchers can select a different default list.
