# libr3moe

The engine-side mailbox of the remote-MoE hand-off (KSR08): the publish, merge, inject and observe kernels. One source,
one library per engine card: `libr3moe.so` (gfx1201) and `libr3moe_gfx11.so` (gfx1100). Both link to
`helpers/libbc_moe_host.so`, which holds the shared segment and the one live generation, so ranks of two card types share
one ledger. A layout with helpers lists the library of each engine card; `archs.yaml` names it (`mailbox:`). The host
side and the helper process are in `../moe-remote`, which is also where this is built from.
