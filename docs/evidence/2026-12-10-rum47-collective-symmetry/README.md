# RUM47: do the two TP ranks declare the same collectives? (card-free)

Question (lead's ranked hypothesis 1 for the whole-helper start failure, "wrong phase" after the 60 s barrier): under
rad0101's expert split the two ranks declare different collective sequences, so only one reaches the host rendezvous.

Check: `qwen4_tp2_collective_declaration_is_rank_symmetric` in `tools/lab/radiance/qwen4-multigpu/whole_expert_contract.cpp`
(run by `check_whole_expert.py` on a source composed with rad0101 over the production set, which is 2.7.0 based). It declares
Qwen4-35B (IQ8R geometry) on ranks 0 and 1 with the recording builder and lists every collective-like op (all_reduce, ar_*, mailbox,
gather, barrier, sync, reduce) in declaration order with its parameters and buffer counts (`expert_base` left out, it is the
rank's own range).

Result, plain TP2 and the 128,128 whole-expert split: 246 collective ops on each rank, identical in order, parameters and
buffer counts. No divergence. The existing contract cases still pass (23,524 checks).

What this rules out and what it does not: ops are declared alike on both ranks, so a rank-asymmetric collective *declaration*
is not the cause. The rendezvous happens later, in `Registry::init_instance` for each resolved (op, band, domain), where the
recording builder does not select kernels. The 2.7.0 change to that function (core/plugin/select.cpp) is the plugin options
as `option.<key>` parameters and the engine's `tp_group` / `ar_windowed`; every rank thread gets the same values from one
registry, so it adds no asymmetry by itself. Next card-free step needs the real builder with the libr4d selector on two ranks:
log the resolved-instance sequence per rank (op, band, domain, kernel) and compare, which needs the engine rather than this fixture.
