"""Stop device serving when a placement hides a missing kernel in one execution band."""
import re

from bigcherry.patcher import Edit, FilePatch


def insert(key, line, addition, marker, *, after=False):
    return Edit(id="band-gate-" + key, mode="replace", anchor=re.escape(line),
                text=line + addition if after else addition + line,
                guard=re.escape(marker), expect_matches=1, max_span_lines=2,
                rationale="Check final rank and band decisions before loading weights.")


CHECK = r'''int Plan::check_device_bands(const Program& prog, int rank, bool allow,
                             const std::string& libraries) const {
    bool failed = false;
    for (size_t i = 1; i < prog.ops.size(); ++i) {
        const OpInfo& op = prog.ops[i];
        if (op.optional_declined || op.lora_declined) continue;
        // Follow Ctx's device-backend site decision. A zero-copy device read
        // of a host allocation is still a device operation.
        bool host = !op.device_bufs && !op.weights.empty();
        bool missing = false;
        for (rad_weight w : op.weights) {
            if (!w || w >= weight.size() || weight[w].site != Site::Host) {
                host = false;
                break;
            }
            const int u = weight[w].unit;
            if (u >= 0 && (size_t)u < units.size() && units[u].missing_device) missing = true;
        }
        // A policy-selected host site can legitimately use a reference row
        // (disk n-gram lookup). The upstream whole-op check still applies.
        if (host && !missing) continue;
        for (const Band& band : op.bands) {
            const auto* device = band.dom[RAD_DOMAIN_DEVICE].row;
            const auto* cpu = band.dom[RAD_DOMAIN_HOST].row;
            if (!device && !cpu) continue;
            const auto* chosen = host ? cpu : device;
            const bool forced = host && (!device || device->reference);
            if (host ? !forced : device && !device->reference) continue;
            failed = true;
            const std::string msg = fmt(
                "rank %d op #%zu %s (%s) band %s: %s row %s%s. Device selection: %s. "
                "Kernel libraries: %s. Supply a library covering this shape or restore the missing format.",
                rank, i, op.op.c_str(), op.base.str().c_str(), band.span.c_str(),
                host ? "host" : "device", chosen ? chosen->plugin.c_str() : "absent",
                forced ? " forced by missing device coverage" : chosen ? " is a reference" : "",
                !band.miss[RAD_DOMAIN_DEVICE].empty() ? band.miss[RAD_DOMAIN_DEVICE].c_str() :
                    device ? device->plugin.c_str() : "no matching device kernel", libraries.c_str());
            if (allow) RAD_WARN("%s (--debug-accept-reference-kernels)", msg.c_str());
            else RAD_ERR("%s", msg.c_str());
        }
    }
    return failed && !allow ? RAD_E_NOKERNEL : RAD_OK;
}

'''

BRINGUP = '''    if (!device_is_host()) {
        std::vector<std::string> kernels;
        for (const auto& plugin : reg_->plugins())
            if (plugin.kind == RAD_PLUGIN_KERNEL) kernels.push_back(plugin.name);
        const std::string names = join(kernels);
        bool refused = false;
        for (const auto& rank : ranks_)
            if (rank->plan.check_device_bands(rank->program, rank->index,
                                               cfg_.accept_reference_kernels, names) < 0)
                refused = true;
        if (refused) return RAD_E_NOKERNEL;
    }
'''

TESTS = r'''TEST(device_placement_checks_every_band_and_reports_the_missing_shape) {
    Plan plan;
    OpInfo op = op_on("gemm", "device");
    op.bands.emplace_back();
    op.bands.back().span = "M > 64";
    op.bands.back().dom[RAD_DOMAIN_DEVICE].row = &row_from(kRef);
    op.bands.back().dom[RAD_DOMAIN_HOST].row = &row_from("fast_cpu");
    Program p = with_ops({op});
    CHECK_OK(rad_gate_reference_kernels(p, false, "serve"));
    int rc = RAD_OK;
    auto msg = stderr_of([&] { rc = plan.check_device_bands(p, 2, false, "device, aref"); });
    CHECK_EQ(rc, RAD_E_NOKERNEL);
    for (auto word : {"rank 2", "gemm", "M > 64", "device, aref", "Supply a library"})
        CHECK(msg.find(word) != std::string::npos);
    (void)stderr_of([&] { rc = plan.check_device_bands(p, 2, true, "device, aref"); });
    CHECK_OK(rc);
    p.ops[1].optional_declined = true;
    CHECK_OK(plan.check_device_bands(p, 0, false, ""));
    p.ops[1].optional_declined = false;
    p.ops[1].lora_declined = true;
    CHECK_OK(plan.check_device_bands(p, 0, false, ""));
    CHECK_OK(plan.check_device_bands(with_ops({op_on("probe", nullptr)}), 0, false, ""));
}

TEST(host_placement_distinguishes_policy_from_a_missing_device_kernel) {
    Plan plan;
    plan.weight.resize(2);
    plan.units.resize(1);
    plan.weight[1].unit = 0;
    plan.weight[1].site = Site::Host;
    Program p = with_ops({op_on("lookup", "device")});
    auto& op = p.ops[1];
    op.weights = {1};
    op.bands.emplace_back();
    op.bands.back().miss[RAD_DOMAIN_DEVICE] = "encoding rejected";
    for (auto& b : op.bands) b.dom[RAD_DOMAIN_HOST].row = &row_from("cpu");
    CHECK_OK(plan.check_device_bands(p, 0, false, ""));
    plan.units[0].missing_device = true;
    int rc = RAD_OK;
    auto msg = stderr_of([&] { rc = plan.check_device_bands(p, 0, false, ""); });
    CHECK_EQ(rc, RAD_E_NOKERNEL);
    CHECK(msg.find("encoding rejected") != std::string::npos);
    plan.units[0].missing_device = false;
    op.bands.back().dom[RAD_DOMAIN_HOST].row = &row_from(kRef);
    CHECK_OK(plan.check_device_bands(p, 0, false, ""));
    plan.weight[1].site = Site::DeviceZeroCopy;
    op.bands.back().dom[RAD_DOMAIN_DEVICE].row = &row_from("device");
    CHECK_OK(plan.check_device_bands(p, 0, false, ""));
}

'''

PLACEMENT_TEST = r'''TEST(device_band_gate_uses_the_actual_host_decision) {
    Fixture f;
    f.prog.ops.emplace_back();  // sentinel
    const rad_weight t = add_ngram_table(f, 8 * MiB);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(rad_gate_reference_kernels(f.prog, false, "serve"));

    cfg.ngram_resolved = TablePlacement::Disk;
    Plan disk;
    CHECK_OK(Planner(in).plan(&disk));
    CHECK(disk.weight[t].site == Site::Host);
    CHECK_OK(disk.check_device_bands(f.prog, 0, false, "cpu"));

    // Flash-Next can serve embed_lookup_q on the device, but the only
    // host implementation for its disk table is the reference row.
    auto& band = f.prog.ops.back().bands.front();
    KernelRow ref = g_host_row;
    ref.reference = true;
    band.dom[RAD_DOMAIN_HOST].row = &ref;
    band.dom[RAD_DOMAIN_DEVICE].row = &g_dev_row;
    CHECK_OK(rad_gate_reference_kernels(f.prog, false, "serve"));
    Plan mapped;
    CHECK_OK(Planner(in).plan(&mapped));
    CHECK(mapped.weight[t].site == Site::Host);
    CHECK_OK(mapped.check_device_bands(f.prog, 0, false, "device, libref"));
    band.dom[RAD_DOMAIN_DEVICE].row = nullptr;
    CHECK_OK(Planner(in).plan(&disk));
    CHECK_OK(disk.check_device_bands(f.prog, 0, false, "libref"));
    band.dom[RAD_DOMAIN_HOST].row = &g_host_row;

    // RAM normally uses a zero-copy device read. The missing device
    // kernel forced the same operation onto the host in this plan.
    cfg.ngram_resolved = TablePlacement::Ram;
    Plan ram;
    CHECK_OK(Planner(in).plan(&ram));
    CHECK(ram.weight[t].site == Site::Host);
    CHECK_EQ(ram.check_device_bands(f.prog, 0, false, "cpu"), RAD_E_NOKERNEL);
}

'''

PATCHES = (
    FilePatch(path="tests/place_test.cpp", language="none", edits=(
        insert("place-include", '#include "place/planner.h"\n', '#include "build/startup.h"\n', '#include "build/startup.h"'),
        insert("place-test", "/* Tables are identified by their readers: a model-level weight read only by embed_lookup is the\n",
               PLACEMENT_TEST, "TEST(device_band_gate_uses_the_actual_host_decision"),
    )),
    FilePatch(path="core/place/planner.h", language="none", edits=(
        insert("reason", "    bool preplaced() const { return tier == Tier::Mapped || host_forced; }\n",
               "    bool missing_device = false;  // host site forced by a missing device band\n",
               "bool missing_device = false;", after=True),
        insert("declare", "    std::string report(const Program& p) const;\n",
               "    int check_device_bands(const Program&, int, bool, const std::string&) const;\n",
               "int check_device_bands(", after=True),
    )),
    FilePatch(path="core/place/planner.cpp", language="none", edits=(
        insert("placement", '            mu.reason = "no device kernel for its op; read from the container\'s mapping";\n',
               "            mu.missing_device = !(ngram && ng == TablePlacement::Disk);\n",
               "mu.missing_device =", after=True),
        insert("bands", "std::string Plan::report(const Program& prog) const {\n", CHECK, "int Plan::check_device_bands("),
    )),
    FilePatch(path="core/engine_bringup.cpp", language="none", edits=(
        insert("bringup", "    RAD_TRY(plan());\n", BRINGUP, "rank->plan.check_device_bands(", after=True),
    )),
    FilePatch(path="tests/build_test.cpp", language="none", edits=(
        insert("include", '#include "build/startup.h"\n', '#include "place/planner.h"\n', '#include "place/planner.h"'),
        insert("test", "TEST(an_op_a_real_library_serves_is_not_a_reference_fallback) {\n",
               TESTS, "TEST(device_placement_checks_every_band"),
    )),
)
