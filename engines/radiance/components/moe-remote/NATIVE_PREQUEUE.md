# Experimental native IQ8R prequeue caller (ENG11)

The prequeue compiles into the helper whenever the core carries the managed device weight-table ownership patch
(`rad0102_native_device_weight_tables`, promoted and composed into the managed Radiance source); a stock core
compiles it out and retains the original non-prequeued native helper path. There is no build option. Whether a helper
uses it is the manifest field `spec.processes.helper_common.runtime.prequeue` (`auto` or `off`), set with
`x-bigcherry.handoff.prequeue` (default `auto`): `auto` takes the prequeue where the helper qualifies (below) and the
original path otherwise, and logs which; `off` never takes it.

The prequeue is restricted to a single static-placement IQ8R helper
with power-save enabled, without warm queues, combine, forced moves,
placement policy or epoch cycling. The native MoeQ program still chooses
existing registered device rows. Only the mailbox front/finish and
native-input staging are new; there is no alternate expert GEMM launcher.

After preparation, the helper warms each small native lane, drains its
stream, and claims its existing native weight-table allocations. It then
maps the current resident generation's tables (including inert pointer
slots for unrouted experts) and leaves them device-owned until shutdown.
The queued front reads the published request on device, checks the
placement bank/epoch, route bounds, ownership and duplicated token/slot
assignments, and updates the claimed table before the native program
executes. The completion kernel publishes only requests that passed the
cancel/publication fence. A canceled queued wait cannot publish results.
The existing small-lane park path first narrows the mapped publication
limit, releases outstanding waits and drains the stream, then re-arms
the limit. Native contexts and resident weight views are destroyed only
after stream synchronization.

The CPU-only Claim contract checks generation matching, monotonically
queued requests, cancellation limits, and refusal to re-arm or release
before a drain. The Python contract checks that the stock build is off,
the experimental build is opt-in, and the explicit managed patch gate
is present. Device compilation/link and these card-free tests do **not**
qualify GPU arithmetic, interprocess ordering, cancellation under load,
quality, or the historic 200.229 tok/s result.

**Live placement (RHP11, contract only):** `Claim::retarget(bank, epoch, stable, valid_bank)` moves a drained, idle claim to
a newer generation (epoch must advance; refused while a wait is queued, while cancelling, unstable, or released), restarting
the sequence as `arm` does. The worker does not call it yet: a move must park and drain the lanes, commit, rebuild the
claimed tables and retarget before reopening; until that is wired the prequeue still refuses non-static placement.

**Remaining ENG11 gates:** compose and rebuild from the current
managed Radiance pin with this build selection and rad0102; validate
live-generation lifetime and fail-closed admission (or retain the
static-only restriction); exercise real queued cancel/drain, reopen and
invalid-route conditions with a GPU lease; compare exact token IDs/top
logprobs against the non-prequeued build; reproduce the fully managed
DFlash2 d3 run and record engine/wall rates and repeatability. Until
these gates pass, leave the selection experimental and ENG11 pending.

## Card-free receipt (2026-12-09)

- The managed rad0102 source rebase check reported 44/44 clean, no failures.
- The C++17 native prequeue contract passed with -Werror and -DNDEBUG.
- Existing cancellation and completion host contracts passed (60 and 23 checks).
- The two Python default-off/opt-in admission tests passed.
- The helper HIP translation unit compiled and linked ON and OFF for gfx1201, gfx1100 and gfx1030 against a preexisting device-table-patched core. A full clean managed composition build and GPU qualification remain pending.
