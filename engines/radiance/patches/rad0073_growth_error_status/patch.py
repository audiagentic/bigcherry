"""RSC18: a running request's KV growth keeps a device error instead of treating it as a full pool."""
from __future__ import annotations
import re
from bigcherry.patcher import Edit, FilePatch

_BEFORE = "        while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {\n"

_AFTER = """        int grew = RAD_OK;
        while ((grew = kv_->ensure_from(r.id, r.n_computed + want, r.n_computed)) < 0) {
            /* BC_RSC18_GROWTH_ERROR: only a full pool is a shortage that eviction or preemption can
             * repair. Any other status, such as a failed loan recall, fails this request with that
             * status and takes nothing from the cache or from another request, as admission does. */
            if (grew != RAD_E_FULL) {
                close_request(s, ReqState::Failed, "kv_allocator", false, true, grew,
                              "cache allocation failed while the request ran");
                failed = true;
                break;
            }
"""

PATCHES = (
    FilePatch(path="core/sched/scheduler.cpp", language="none",
              description="running loop: only RAD_E_FULL is KV pressure", edits=(
        Edit(id="running-growth-status", anchor=re.escape(_BEFORE), mode="replace", text=_AFTER,
             guard=re.escape("BC_RSC18_GROWTH_ERROR"), expect_matches=1, max_span_lines=2,
             rationale="the loop head is the one place the running loop reads the growth status"),
    )),
)
