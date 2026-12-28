---
id: RSC38
order: 4
plan: run-serving-configuration
state: completed
created-at: '2026-12-21T11:01:44.067970+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
priority: P1
work: L
---

# Load any config by name on one port: restart on request, with each config's own power, memory sizes and helpers

## Description

Owner asked on 2026-12-21 whether bc-serve is too custom and whether upstream functions such as autoloading can be passed through. Upstream Radiance serves several models behind one port (docs/MULTIMODEL.md: on-demand load by the request's model name, park or unload of idle models, idle TTL, groups, hot reload). bc-serve's managed start refuses a config with more than one model (engines/radiance/components/serving/bc_serving_managed_bind.cpp), a scoping choice of RSC02, not a measured rejection. The stock entry (radiance --config) is still in the engine. Related: bc-model regenerates BC_ROOT/configs/NAME.yaml from the release at every start, so a local config change is lost.

## Steps

### What is left, in the owner's order: place 4 of 6 (28 December)

1. Pull request 1, the front, is on main (#3960). A live swap from the 27B to Glimmer and back passed.
2. Pull requests 2 and 3 went in as one (bigcherry-4, the disk part by codex-rum64-212): conversations kept over a swap in RAM or on disk, with the
   card window. Results under Validation. The item is closed with it.

### All steps

1. [x] Study of bc-serve and upstream's fleet, 2026-12-22. The split design was rejected by the owner the same day.
2. [x] Proof with serve and stop, 2026-12-23: 27B, Glimmer, 27B, with the conversation kept. The fault it found (the newest conversation was lost when the RAM cache was full) is fixed in rad0082. Results in the notes. Flash-Next with its helpers was not part of it; step 3d covers it.
3. [x] `bc-serve front`.
   - [x] 3a. Code in #3720: relay, swap queue, model list, API key, failed start, idle stop, tests with a fake child. Reviewed, GO at bee739476. The later commit only merges main.
   - [x] 3b. The code of #3720 is on main in a new pull request (PR 1 below), 28 December. A swap still loses the conversations; its text and the README say so. bigcherry-3. S.
   - [x] 3c. **Conversations are kept over a swap** (design: PR 2 below). No layout sets `prefix-cache-save`, so today every swap loses them, against the owner's rule. No cards to write it. bigcherry-4. M.
   - [x] 3d. Live swaps, one card window of about 25 minutes (see Validation). bigcherry-4. Then merge the new pull request.

### Detail of the open steps (28 December)

One port, load by name. Three pull requests and one card window. Read from source. Where this differs from "Kept caches" or the validation table below, this section holds: the session owner, not the front, decides what fits.

#### PR 1 = step 3b: the front on main (S, no cards)

Done on top of the parked code:

1. The layouts come from `--configs`, else `BIGCHERRY_CONFIGS`. Without a folder, or without one layout to serve, the front stops and names both.
2. A layout that this engine cannot serve (unreadable, `min-release` above this release, its model file missing, not on 127.0.0.1) is left out of the model list
   with one line naming the file and the reason. The others are served.
3. A session that starts its engine again (RSC55) stays one session for the front; a fake-child test covers it.
4. Every layout of the repository must be one the front can list; the test runs in the layout check.

Live check, 28 December: 27B, Glimmer, 27B through one port on the three cards. The code word was found each time, a request of 1,500 tokens that was running when the
swap was asked for finished first, and the second 27B start used its stored plan. From request to full answer: 40 s for a first start that also measures, 40 s for the swap to Glimmer
(also a first start, with 600 tokens of reasoning), 31 s for the swap back. The second 27B request had no cached tokens, as expected until PR 2.

#### PR 2 = step 3c: keep conversations in RAM over a swap (M)

**Change of place.** The present plan lets the front decide what fits. It would have to predict the next model's memory
from a stored plan ("need(C), may be unknown"), and half of its rules exist only for that. The session owner knows the
number: it holds the manifest and reads the host's free memory before it starts the engine. So the owner decides, and the front
only passes a folder. A single model started with `bc-serve serve` can then use it too.

    bc-serve serve NAME ... --keep-cache-dir DIR        # the front passes this; without it nothing changes

Owner, before each engine start:

```
kept  = files DIR/*.kv, oldest first, this config's own file last
free  = min(MemAvailable, room of every cgroup above us)

1. size the start as if the kept files were free memory:  free + sum(kept)
2. while free < demand of this start and kept is not empty:
       delete the first of kept; log its name and size; read free again
3. serving start only (never the measuring one):
       n = RAM cache + snapshots of this start
       own = size of this config's file, 0 without one
       if free space of DIR + own >= n  and  free + own - demand >= n:
             pass DIR/NAME.kv to the engine
       else  delete the own file; no saving in this run; one log line says why
```

- **Point 1 is needed.** An automatic RAM cache is sized from free memory, and since RSC55 5b a size that does not fit is
  lowered instead of refused. Without it, kept files of other models would quietly shrink the next model's cache.
- In 2, `demand` includes the time when the engine loads its own file: file and memory exist together, so `own` does not
  count as free there.
- The path goes into the engine admission document (new field `prefix_cache_save`, set where the engine applies the
  admission). It is in no layout and not in the plan key, so no start measures again because of it. A path stated in a
  layout wins.
- No file when a card shares memory with the CPU (there the option changes the memory plan), when the RAM cache is off, or
  with `checkpoint_share = resumable`. One log line each.
- After `running`, the owner deletes a file that is still there: it did not match.
- Folder 0700, files 0600, no links, owned by us; `.tmp` files are removed at a start. One folder per front run folder, as
  already planned.
- Front option: `--keep-cache ram | off`, default `ram`; folder `/dev/shm/bc-front-<uid>-<id>`.

**What this removes from the plan:** need(C) from stored plans, "need unknown", the check at the front, and the second
check before a copy. 22 test cases become about 12, in the session's tests with a fake engine and made-up memory
figures:

| Case | Expected |
|---|---|
| Room for all | every file stays |
| Next model needs room | oldest first, own file last; stops as soon as it fits |
| Automatic RAM cache with kept files present | same size as without them |
| Need 20, free 23, own file 8, 3 left in the folder | loaded and saved |
| Same with free 19 | own file dropped, start goes on |
| Folder too small, or cgroup limit tight | no saving, start goes on |
| First start of a model (measures) | the measuring engine gets no path; the serving one does |
| File does not match | gone after `running` |
| Shared memory, RAM cache off, resumable, path in the layout | as above |
| Folder is a link or another user's | refused, nothing deleted |
| Two fronts, same model | separate files |
| Plan key with and without the option | equal |

**Step 3d, one card window of about 25 minutes,** as written in the item, after PR 2's tests. Every layout used needs a
stored plan before.

#### PR 3: the disk option (S to M)

The owner asked for "dropped or stored on disk, by option". Dropping is the default and comes with PR 2. Disk is
`--keep-cache disk` (always) and `--keep-cache-overflow disk` (only what does not fit in RAM). It adds the move between
two folders: write `.tmp`, sync, rename, delete the source; any error drops the file. Same place in the owner, step 2 "delete"
becomes "move". No card window; the tests use small folders.

#### Order and owner

PR 1, PR 2, card window, PR 3. bigcherry-4 has the item; PR 1 can start when a branch place is free. PR 2 touches session.cpp
and the admission document, as NCK27 part B does: start it after that has merged.

Nothing here needs a decision from the owner: the rules (RAM first, nothing put back into VRAM, drop or disk by option,
several models) are unchanged.

## Detailed Solution & Technical Design

Design 2, 2026-12-22 (AEDT). Restart on request. Proposed; nothing is implemented and the proof has not been run. It replaces the split design of the same day, which the owner rejected: every model must load by name with the settings of its own config. Code references are to the Radiance 2.12 bump base (upstream 45bdf760).

### What the user gets

One port that stays up. A request names a config; if another one is loaded, the front lets its requests finish, stops it through the normal session stop (which restores power), and starts the named config with the same managed start as today, reusing its stored plan. Power profile, memory sizes, helpers and cards are whatever that config says: there is no second launch kind and no hand-written value. One config is loaded at a time.

### Where the front lives

A new `bc-serve front` command. It holds the public port, starts `bc-serve serve CONFIG` as a child (the config keeps its own loopback port, so its stored plan is reused), asks the existing control socket for its state and stop, and relays bytes.

| Part | Lines, estimated |
|---|---|
| Listener, request head and body, relay in both directions | 250 |
| Swap state (idle, loading, loaded, draining, stopping), queue, limits | 200 |
| Model list, errors, keepalive while waiting, idle stop | 100 |
| Command line | 50 |
| Card-free tests with a fake child | 300 |

Upstream's `server/front.h` (453 header and 1,987 source lines) routes to model servers inside one engine process. It cannot restart a process or own helpers, so using it would still need the same relay, plus engine changes. It is not used. Its behaviour is copied where it applies: waiting requests, a stream kept open with comments, 503 with Retry-After.

### Names

- A request names a config (`qwen27b-tp3-q8`, `flashnext-4gpu-bf16i8`). `/v1/models` lists each shipped or local config whose model file exists under the model root, under its own config name, with its state. No config is renamed.
- A model key (`qwen27b`, `flashnext`) also works when one config has it, or when the command line states which config it means (`--default qwen27b=qwen27b-tp3-q8`). Ten shipped files share `flashnext`, so the front does not guess: it answers 404 and lists them.
- The front rewrites the request's `model` to the key the engine knows.

### Behaviour

| Case | Rule |
|---|---|
| Request for another config while one is generating | Running responses finish first. Later requests for the loaded config queue behind the waiting one, so a busy client cannot hold the swap off for ever |
| Request arriving during a swap | It waits, at most `--swap-wait`, then 503 with Retry-After. The default is not a new number: it is the session's health wait (15 min), which already bounds the slowest start accepted. Running generations are never cut by this limit |
| Streaming | Relayed as received. A stream waiting for a swap gets an SSE comment at intervals; a failure then arrives as an error event |
| Cancel | Closing the client connection closes the connection to the engine, which cancels. A waiting request whose client leaves is dropped from the queue |
| Failed start (exit 96, 97 or 98) | Every waiting request gets 503 with the session's reason. Nothing stays loaded; the next request tries again |
| Loaded model dies | Same as a failed start; the next request starts it again |
| Idle stop | `--idle-stop DURATION`, off by default |
| Front stops | It stops its child first, through the normal session stop |

### Lease

The front knows no lease tool. An optional command prefix runs each child (`--hold 'agent-lease acquire gpu --ttl 12h --purpose front --'`), as `bc-model` does today, so the lease is held exactly while a model is loaded or loading and ends when the child exits. If the prefix command refuses, its message (which names the holder) is returned in the 503. Without the option nothing changes for a machine that has no lease system.

### Conversations

A swap stops the engine, which would lose the conversations in its host KV tier: the next request reprocesses its whole prompt. This is the main cost of the design, and upstream already has what removes it.

- **`prefix-cache-save: FILE`** writes the host KV tier and checkpoint snapshots on a graceful stop (SIGINT, which the session stop sends) and loads them at the next start of the same model, build and KV layout, then deletes the file. It survives a process restart by design, and one saved slot holds every tensor-parallel rank's shard. It needs a `.rad` model and a host tier.
- **The managed start accepts it** as far as reading the code goes: it is an ordinary engine option, not one of the fleet-only settings the managed start refuses, and the engine reads it from the admitted YAML. It is part of the stored plan's key, so adding it means one new measuring start. Not run.
- **`memory.disk-tier` does not help.** Its help text names a "prefix-cache disk tier", but at this base it only holds the copies of parked fleet models, and files of a process that has exited are deleted at the next start (`--prefix-cache-dir` was removed). The managed start refuses the key.

So the first stage keeps conversations with `prefix-cache-save`. To check in the proof or before it: that the 60 s stop grace covers writing a tier of up to about 33 GiB (upstream's guide says to raise the stop timeout), the time it adds to a swap, and whether a relative file name resolves in a directory the front chooses, so that shipped configs carry no host path.

**With the `overlap` cache method the save is incomplete as the code stands** (read, not run). `overlap` (set by the Qwen 27B configs) copies an entry to the host when it nears the end of VRAM, so entries can live only in VRAM. The save writes only entries that have a host copy. Before writing, it waits for outstanding copies through the tiers' own queue, which an exclusive method does not use, so it makes none, and an idle engine makes none either. The most recent conversation can therefore be missing from the file. `copy-all` queues a copy for every published entry and is covered. The fix belongs in our cache-method patch (rad0082): the shutdown drain asks the prefix cache, as the step loop does. The swap test checks it: cached prompt tokens after reload with each method.

**Where the file is kept.** The file is written with ordinary buffered writes and `fsync`, then renamed into place; the next start reads it and deletes it.

| | On SSD (ordinary file) | In RAM (file on a tmpfs) |
|---|---|---|
| SSD writes | the whole tier at every stop, up to about 33 GiB | none |
| Reload | from the page cache while RAM is free, else from SSD | from RAM |
| RAM | given up by the kernel when anything else needs it | held until loaded or cleared (swap is 2 GiB) |
| Time at a swap | includes the SSD write, because `fsync` waits for it | a memory copy |
| Reboot | kept | lost |

So an ordinary file already gives "RAM if possible, else SSD" for reading, with no code of ours; only the write is always paid. A tmpfs needs room: the container's `/dev/shm` is 32 GiB and also carries the helpers' transport, so it would need its own mount. Files of models that are not loaded stay cached while RAM is free. There is no cache layer of ours.

**One choice per config:** `x-bigcherry.service.keep-conversations: ssd | ram | off`, `ssd` by default. `ram` uses the tmpfs when its free space covers the config's host tier, and otherwise the SSD path, and says which. Nothing is refused for lack of room. The session owner passes the path to the engine at admission, as it already does for the host tier size, so no config states a host path.

**Clearing:** one file per config, overwritten at each stop and deleted when loaded, so it does not accumulate. `bc-serve front cache list` shows each file with its size and place; `cache clear [CONFIG]` removes one or all, with any unfinished `.tmp`.

**After a new release** the identity check (build, model file, KV layout) fails and that config starts cold once.

**Weights are not kept in RAM.** The loader reads the container with `O_DIRECT` and reads it buffered only where the filesystem refuses that, dropping those pages again. A recently used model is therefore read from the SSD again, and no setting changes it (`core/engine_load.cpp`). Keeping weights in RAM would need the model file on a tmpfs, which holds its whole size, or a small change to the loader to read through the page cache; upstream notes that buffered reads are about a third slower from a cold disk. Decided 2026-12-22: not now. The estimate is about 30 lines of loader patch (an option, the two open sites, skipping both cache drops; `RAD_DIO_BUFFERED` exists and has no user), and it could save at most the container read, about 10 s for the 27B or Glimmer, unmeasured, while the first cold load gets slower.

### What a swap costs

Load times from recent Gate E logs: 27B 15 s, Glimmer 16 s, Qwen4 89 s, Flash-Next 134 s. A swap also has the old model's drain and stop (card release wait, power restore) and the new start's checks: YAML inspection about 0.2 s, engine identity 0 to 3 s, plan replay about 0.6 s and helper start about 1 s, from stored session records. A config started for the first time also measures (about 4 to 10 s recorded for the dense configs). The stop side has no recorded figure; the proof records it.

What would shorten it: model files already in the page cache; the stored plan (already used). Later: parking the 27B and Glimmer in host RAM instead of stopping, only if power settings and helpers can follow a park.

**The recorded loads of one Gate E run are not typical.** That run shared the machine with a 55 GB model copy and an engine build: Qwen4 took 89 s against a median of 22 s (199 loads; its container read ran at 0.7 GB/s instead of 3.2), and Flash-Next 134 s against a median of 84 s (124 loads of `flashnext-4gpu`, fastest 74 s). Flash-Next's engine log has no timestamps, so most of those 84 s are not broken down yet: the container read is 8 s and the n-gram table copy 35 s in the disturbed run. If a large part of the rest is avoidable, it is the best target for faster swaps.

### What it does not do

Two models loaded at once; a swap faster than a load; configs on different cards side by side. `bc-model` keeps working and gains no second launch kind; the front can replace its start path later.

### Proof, one card window of at most 20 minutes (not run)

It uses today's `bc-serve serve` and `stop` only, so it can run before any front code, and measures what a swap would cost, with `prefix-cache-save` set in copies of the configs (the 27B once with `copy-all` and once with `overlap`): 27B, Flash-Next with helpers, Glimmer, 27B again, each config once before by `explain` so nothing is surprising. The engine's output is piped through a timestamper, which breaks down Flash-Next's start at no extra card time. The run is also the card check of the `overlap` save fix (rad0082): a 27B conversation, swap away and back, and cached tokens above zero for its last turn. For each: time from stop to a first token, the session record's phase times, power settings read back against the config's profile (and stock after the stop), the plan's host pool and host KV sizes against that config's earlier start, the helper processes present and gone after the stop, and one short answer; for the 27B's second start, the cached prompt tokens of the same conversation and the time the save and load took. Go: all four start with their own settings, every stop leaves cards released and power restored, and the 27B answers from its saved conversation. No-go: any of those fails.

The front itself is then tested card-free with a fake child (queue, limits, streaming, cancel, failed start, idle stop), followed by one short card check of the same four swaps through the port.

### Decision for the owner

The owner asked for load-by-name for every model and for conversations to be kept in RAM where RAM allows: if the proof passes, the front is built. It runs after the 2.12 work, when the cards are free.

## Code Samples & Guidance

The swap queue is built in #3720 (`front.cpp`, `front_queue.h`). This is step 3c only.

### Kept caches

Owner's rules (2026-12-22): at unload the whole VRAM cache goes to the RAM cache. At reload nothing refills VRAM; a request finds its conversation in the RAM cache as usual. A cache too big for RAM is dropped or stored on disk, by option. Several models may keep their caches at once.

The engine does this already with `--prefix-cache-save FILE`: at a normal stop it writes the RAM cache, the newest VRAM conversations (rad0082) and the snapshots; at the next start it loads and deletes the file. With the file in `/dev/shm` this is RAM to RAM. What is missing is somebody to set it.

| Front option | Default | Meaning |
|---|---|---|
| `--keep-cache ram`, `disk` or `off` | `ram` | where a stopped model's cache waits |
| `--keep-cache-overflow drop` or `disk` | `drop` | what happens when it does not fit in RAM |

**How the engine gets the file name.** bc-serve gets `--keep-cache-file FILE` and puts it in the engine admission document, next to `kv_mib` and `checkpoint_slots`. The engine's admission sets `cfg_.prefix_cache_save`. So no layout and no generated YAML changes. A file stated in the layout wins.

**Plan key.** In the engine the option sets `need_kv_host`. On cards with their own memory that changes nothing in the memory plan: `host_pinned` stays 0 and the RAM cache is there anyway. On a machine where CPU and GPU share memory it does change it, because the engine then keeps a separate RAM cache that it would otherwise fold away. So: any card with `unified` set means no automatic file, with one log line. Then the value can stay out of the plan key. With the RAM cache off, no file either.

**One rule above all: the next model must start.** A kept conversation never takes memory that a start needs. When in doubt, drop it.

```text
room():      min(MemAvailable, free bytes of every memory cgroup above us)   # files in tmpfs are already missing from both
need(C):     host bytes of C's stored plan: pool, RAM cache, snapshots, tables, reserve    # may be unknown
own(d):      size of C's own kept file in folder d, else 0     # the engine deletes it after loading, before C saves again

can_save(n, d):   # will C be able to write n bytes to d when it stops? C's own memory is still taken at that moment
    free bytes of folder d + own(d) >= n
    and for the RAM folder: need(C) is known and room() + own(d) - need(C) >= n

before starting config C:
    # 1. give the next model its memory, one file at a time, oldest first
    for f in kept RAM files except C's, oldest first:
        if need(C) is known and room() >= need(C): break      # measured again after each file
        move_to_disk(f) if overflow = disk and it fits, else delete f
    if C has a kept RAM file and (need(C) is unknown or room() < need(C)):
        # while the engine loads, the file and C's memory exist together, so own() does not count here
        move_to_disk(C's file) if overflow = disk and it fits, else delete it; say so
    # 2. where C will save
    size  = RAM cache + snapshots of C
    place = RAM  if keep = ram and can_save(size, RAM folder)
            disk if (keep = disk or overflow = disk) and can_save(size, disk folder)
            none otherwise; one log line says why
    # 3. one path serves loading and saving
    if place = none:
        delete C's kept file, if any, and say so; start WITHOUT --keep-cache-file
        # left in place it would come back at a later start with old conversations
    else:
        if C has a kept file in the other folder:
            disk -> RAM: right before the copy check again: free bytes of the RAM folder >= file size
                         and room() - file size >= need(C); if not, place = disk, or delete the file when disk cannot save
            RAM -> disk: move_to_disk; if that fails, delete the file
        start with --keep-cache-file = C's file name in place

move or copy between folders:
    write NAME.tmp in the target folder, fsync, rename to NAME, then delete the source
    any error (full disk, read error): delete NAME.tmp and report failure; the caller decides about the source
```

Example: C needs 20 GiB, 23 GiB are free, and its own file of 8 GiB lies in RAM with 3 GiB left in that folder. Loading works (23 >= 20). Saving 8 GiB works too: 3 + 8 >= 8, and 23 + 8 - 20 = 11 >= 8. So it stays in RAM.

Other programs also use memory, so the numbers are read again right before a copy into RAM. An unreadable or changing cgroup file counts as no room. An unknown need, as at a first start, means no saving to RAM in that run.

**Files.** Each front has its own folder, so two fronts never touch each other's files: `/dev/shm/bc-front-<uid>-<id>/<config>.kv` and `<work root>/cache/kept/<id>/<config>.kv`. `<id>` is the first 16 characters of the SHA-256 of the absolute run folder, so a restarted front finds its own files. The run folder is already locked by one front. Folder mode 0700, files 0600, because they hold conversations. The front refuses a folder that is a link or has another owner. At its start it removes left-over `.tmp` files in its own folders; `off` removes all kept files there.

**When a file does not match** (new release, other model file, other cache format), the engine starts cold and leaves it. The front removes a file that is still there after its config reached `running`.

**Stop time.** Writing took about 1.6 s for 4.2 GiB in RAM. The stop grace is 60 s. If the engine has not finished by then it is killed and the conversations are lost, with a warning. The stop itself must still release the cards. A save that fails for lack of space loses the conversations and leaves no `.tmp`; the swap goes on.

**Limit of this design:** after a crash of the engine or the host nothing is kept. That was accepted with the owner's rules.

The refusal in `manifest_writer.cpp` for `checkpoint_share = resumable` stays for a file stated in the layout. For the front's file it becomes: keep nothing, with a warning.

## Files

- #3720: `engines/radiance/components/serving/front.cpp`, `front_catalog.h`, `front_routes.h`, `front_queue_test.cpp`, `front_test.py`, `main.cpp`, `README.md`
- 3c: a new `front_cache.h` with its test, `front.cpp` (options, before `launch`), `main.cpp` and `session.{h,cpp}` (`--keep-cache-file`), `v2/engine_admission.{h,cpp}` and the patch that applies the admission in the engine, `manifest_writer.cpp` (the refusal)

## Validation

**Step 3c, without cards.** Fake child, made-up `/proc`, cgroup and free memory, small made-up RAM and disk folders:

| Case | Expected |
|---|---|
| Room for all | every config's file is kept in RAM |
| The next model needs the room | the oldest file goes first; the file of the config about to start goes last |
| Removing the first file is enough | the second stays |
| Room is short even without the other files | the next model's own file is dropped, and the start goes on |
| Overflow `disk` | the file moves to disk and is used at the next start |
| Reload that just fits: need 20, free 23, own RAM file 8, 3 left in the RAM folder | loaded and saved in RAM, the same file name |
| The same with free 19 | file dropped or moved to disk, the start goes on |
| Need unknown (first start, new plan key) | RAM files give way; saves to disk if allowed, else nothing is kept |
| No place to save, but an old file of this config exists | file deleted, option left out, nothing old comes back at a later start |
| Too large for the RAM folder | disk or nothing, by option; the start goes on |
| Kept disk file larger than the RAM folder | used from disk |
| MemAvailable large, cgroup limit tight | the cgroup decides; files give way |
| Memory taken by another program between check and copy | the second check stops the copy; disk path used |
| Disk full while a file moves out of RAM | no `.tmp` left; the file is dropped if the start needs its memory |
| Disk or RAM folder full while the engine saves | conversations lost with a warning; the swap goes on |
| Shared CPU and GPU memory | no file, one line says so, plan unchanged |
| RAM cache off in the layout | no file, one line says so |
| A file stated in the layout | used unchanged |
| A file that no longer matches | removed after `running` |
| Two fronts with different run folders, same config | each sees only its own file; stopping or `off` in one leaves the other's |
| Front restarted with the same run folder | finds its files |
| The folder is a link or belongs to another user | refused, nothing deleted |
| `off` | no file, old ones in this front's folders removed |
| Plan key and manifest with and without the option | equal |
| Folder and file mode | 0700 and 0600 |

**Step 3d, live swaps through the port.** Whole `gpu` lease. Front with `--configs layouts/radiance/production`, an API key, loopback address, a run folder in the task's scratch. Every layout has a stored plan before the window; otherwise the first start also measures. No layout is changed for the test.

| # | Request | Check |
|---|---|---|
| 1 | No key | 401; nothing starts |
| 2 | `qwen27b-tp3-long-q8`, a conversation of about 20,000 tokens, two turns | answer; power profile and cache size equal to a direct start |
| 3 | `flashnext-4gpu`, streaming, sent while a 27B reply is still running | the 27B reply ends complete; the waiting stream gets comments, then the answer; three helpers run |
| 4 | `nemochonk-tp3-xtx`, then `glimmer15-tp2-xtx-iq8r`, then `qwen4-tp2-xtx-iq8r`, one short request each | an answer from each; no helper process left after Flash-Next |
| 5 | `qwen27b-tp3-long-q8` again, third turn | cached prompt tokens at least the two earlier turns less one block, unless the log says that its file gave way |
| 6 | A request that waits for a swap, client closed | it leaves the queue; no swap for it |
| 7 | Stop the front | its child stops first; cards released, power as before the test |

For each swap record the seconds from the request to the first token, split into drain, stop with save, start with load, and first token.

**Pass:** all checks hold, no value is written by hand for a model, and the speed of one short reply per model is within its usual spread.

**Stop at once** when a card stays held, power stays applied, or a helper survives its engine.

**Already tested without cards in #3720:** queue order, limits, streaming, cancel, failed start, idle stop, API key.

### Results, 28 December 2026 (AEDT): kept caches and step 3d

Without cards: component tests of the serving component pass (keep and disk units, session cases with a fake engine including the real `bc-serve serve --keep-cache-dir` command, front HTTP test). Full host suites at ee5365f0a: 7253 passed, 122 skipped, 1 failure (undeclared flags), fixed and that test rerun.

Live swaps through `bc-serve front --keep-cache-overflow disk`, production layouts, whole `gpu` lease, stock power: 12 of 12 checks.
- Request without a key refused. 27B conversation of 24,000 tokens, two turns. Flash-Next asked for while a 27B reply ran: the reply ended complete (1,500 tokens), the waiting stream got 59 comments then its answer (120 s, first start of that layout). NemoChonk, Glimmer and Qwen4 answered; no helper process left after Flash-Next.
- 27B again, after four other models: 24,000 of 24,042 prompt tokens cached. Its file: 2.39 GiB on disk (its 65 GiB RAM cache cannot go to the 32 GiB `/dev/shm`), saved in 6.8 s and 13.3 s at two stops, loaded in 0.8 s.
- Flash-Next and Qwen4 files stayed in RAM. NemoChonk keeps none (resumable checkpoints). A waiting request whose client left caused no swap. Front stop: no GPU process left, card memory released.
- Helpers' shared segment with Flash-Next loaded: 111 MiB of a 32 GiB `/dev/shm`. No share of the mount is reserved for it.

The first two runs found two faults, both fixed: every start through the front exited 2 (the command resolved the config before reading it), and the disk rule asked for twice the cache's capacity, so the 27B was never kept.

**Limits and what was not checked.**
- Save time to disk is 0.18 to 0.35 GiB/s here (RSC44 saw 0.38), so about 11 to 20 GiB fit the 60 s stop grace; a larger cache is killed and lost. `x-bigcherry.limits.stop-grace-s` raises it. A full cache was not saved.
- Qwen4, Glimmer and Flash-Next were not asked to resume a conversation; only the 27B was.
- Power profiles were not applied (no `--allow-power-apply`), decode speed per model was not compared, and drain, stop, load and first token were not timed apart.

## Effort & Risk



## Standards



## Acceptance Criteria

Owner requirement (2026-12-21): autoload covers every served model, including Flash-Next with its remote-MoE helper processes (Qwen 27B, Qwen4, Muse Glimmer, Flash-Next, and models added later, from configuration with no model names in code). A request naming a configured model loads it without a manual stop and start; its helpers start and stop with it; single-model speed does not regress; power settings are applied per model and restored; duplicated bc-serve code is removed; a local config change survives a restart.

## Notes

Proposed, not decided: the approach is chosen after the study in step 1 and 2. Existing constraints: budgets derived from the runtime, one bc process at a time documented and not enforced, no legacy readers or aliases, GPU leasing is platform-only and bc-serve must not depend on it.

2026-12-21 (AEDT) cache sizing on installed 2.110.3.0, each config started once at max-model-len 1048576, not load-tested (tokens of cache / longest session). The second size of each raises gpu-headroom-mib by 40% of the limiting rank's measured pool. Qwen 27B bf16_i8: 930,656 / 930,656 and 535,008 / 535,008. Flash-Next bf16_i8: 941,224 / 941,224 and 529,872. Flash-Next i8: 1,283,784 / 1,048,576 and 836,032. Qwen4 i8: 3,131,764 and 1,859,552 (session 1,048,576); Qwen4 bf16_i8 refused: the qwen4exp_fp8 plugin does not serve that packed cache. Glimmer i8: 2,363,200 and 1,383,488 (session 1,048,576). These configs are local, outside releases: the launcher regenerates its config from the release at each start, so they are served directly.

2026-12-23 (AEDT), swap test on bc-radiance-2120.3.1 (today's serve and stop; prefix-cache-save on a tmpfs, so RAM only):
- 27B (23,525-token conversation), stop, Glimmer, stop, 27B: cached 23,488 of 23,957 prompt tokens with overlap and with copy-all. Saved file 2.29 GiB (2.48 GiB at the next stop), written and loaded in about 1 s, gone after the load. Stops 0.7 to 4.0 s, cards released, power settings as before.
- host-kv-mib 4096 with two such conversations: both kept by both methods (47,008 tokens, 4.40 GiB), so this did not fill the host tier. The overlap gap (entries held only in VRAM once the host tier is full) is still untested.

2026-12-23 (AEDT), swap test with a full host tier (host-kv-mib 2048, two 23k-token conversations, B the more recent), cached prompt tokens after stop and start, A / B:
- overlap: 23,296 / 0. The most recent conversation is lost whole: its entries were in VRAM only, and upstream writes the file from host copies.
- copy-all: 16,384 / 16,384. Both lose their tails.
The stop rule applies: the shutdown drain is fixed before any front code. Design for the lead's ok:

```
shutdown, step loop stopped, before upstream's PrefixCache::save (both methods):
    room = host slots; keep = {}
    for conversation, most recently used first:
        for entry in its chain, from the start:          # a conversation keeps its start and loses its tail
            if entry in keep: continue
            if room == 0: break
            keep += entry; room -= 1
    drop the host copies of entries not in keep
    copy the VRAM-only entries of keep into the freed slots (flush_copies)
    log one line: conversations kept, shortened, dropped, bytes
```

It lives with the cache method patch (rad0082), upstream writes the file unchanged. Test: card-free selection test (order, start kept, shared prefixes counted once, snapshots only for kept lengths); the same card run, pass: B cached as far as before the stop (23,296 or more), A the rest of the room, stop inside the grace, same continuation text as without a swap. Stop rule: B still short, a changed continuation, or a save past the stop grace: drop the change and record that a full host tier loses the newest turns at a swap.

Shutdown drain built and card-tested (node/rsc38-drain, Qwen3.6 27B tp3 q8, overlap, host tier 2048 MiB, two conversations of 23.6k tokens). Before: the most recently used conversation came back with 0 tokens cached. After: 23,552 of 23,827 (pass line 23,296); the older one 16,384 (was 23,296: it now gives up its tail instead). Conversation text identical with and without the swap (136,625 bytes). With room for everything: 23,680 cached, as before. copy-all unchanged (16,384 / 16,384). Stop 2.0-5.2 s, save about 1.6 s for 4.2 GiB; the file is in /dev/shm and is gone after each load. Ordering is CacheMethod::saved_before (newest first, a conversation from its start). Not done: a log line naming what was kept and dropped. The draft's first selection (drop only host-only entries) did nothing on this case, because both conversations were still in VRAM.

2026-12-24 (AEDT): the front is also how the public image serves several models (RUM72, owner's direction of the same day). One addition to step 3: the front checks the API key itself before the model list, a swap or a relay, because the engine behind it is not reachable from outside. Without a key it listens on the loopback address only. Test: a request without the key gets 401 and stops nothing.

**Parked, 27 December (branch limit).** #3720 is closed without merging; its last commit is `899940a07` (GitHub keeps it: `git fetch origin refs/pull/3720/head`). The front is reviewed and merged cleanly on 27 December. Step 3c (keep conversations over a swap) is not written and step 3d needs the cards. To resume: make a branch from that commit when step 3c starts, merge main, then 3b to 3d as written. The feature is still wanted.

## Change Log

- 2026-12-21T11:01:44.067970+00:00 (created-by): Created by bigcherry-1
- 2026-12-21T11:02:06.193816+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-21T11:02:43.485262+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-21T12:39:23.982201+00:00 (updated-by): Updated: section:notes
- 2026-12-22T06:27:17.764167+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-22T08:27:22.064536+00:00 (updated-by): Updated: section:title, section:steps
- 2026-12-22T19:57:06.008830+00:00 (updated-by): Updated: section:code_samples, section:validation
- 2026-12-22T20:22:27.078198+00:00 (updated-by): Updated: section:notes
- 2026-12-22T20:32:45.281829+00:00 (updated-by): Updated: section:notes
- 2026-12-23T00:37:43.637317+00:00 (updated-by): Updated: section:notes
- 2026-12-24T00:12:31.847244+00:00 (updated-by): Updated: section:notes
- 2026-12-25T11:20:58.224688+00:00 (updated-by): Updated: section:steps, section:files, section:validation
- 2026-12-25T11:22:00.839013+00:00 (updated-by): Updated: section:steps, section:code_samples, section:files, section:validation
- 2026-12-25T11:24:06.876922+00:00 (updated-by): Updated: section:code_samples
- 2026-12-25T11:24:06.984026+00:00 (updated-by): Updated: section:validation
- 2026-12-25T11:26:31.403276+00:00 (updated-by): Updated: section:code_samples
- 2026-12-25T11:26:31.536769+00:00 (updated-by): Updated: section:validation
- 2026-12-25T11:27:02.927285+00:00 (updated-by): Updated: section:validation
- 2026-12-28T04:58:36.217242+00:00 (updated-by): Updated: section:validation
- 2026-12-28T04:58:38.600433+00:00 (state-transition): State: pending → completed
