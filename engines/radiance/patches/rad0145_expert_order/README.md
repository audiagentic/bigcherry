# Load-time expert placement

Use the experimental recipe `nck26-expert-order` to record a final `--expert-stats` snapshot with
the model digest. Set `x-bigcherry.tuning.expert-order` to its absolute path alongside an explicit
expert split. The file must remain unchanged through admission. The model artifact, architecture,
trunk widths and expert counts must match. Incomplete recordings, helpers and unsupported plugins
are refused. The production engine cannot apply this setting.

Only routed trunk experts move. Shared and draft weights retain their original positions.
Counts determine placement once at load. Equal counts use checkpoint ID order, and equal rank
loads use rank order. The router retains its fused selection. Its tie winners and the rounding
of sums across ranks can therefore differ from the original model. Compare against the same
permutation applied to the checkpoint, including the router and bias. Inspect recorded selections
before and after per rank, then verify a new recording still uses checkpoint IDs.
