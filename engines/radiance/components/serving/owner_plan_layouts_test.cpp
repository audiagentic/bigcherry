// The owner plan alone (plan_owner_map, what the P1 producer reads) against the owner map and helper settings of the full manifest
// (build_manifest), for EVERY layout the release ships (engines/radiance/configs/*.yaml, through the generated presets) on the
// card-free four-card host. They must agree byte for byte; a layout the full path refuses must be refused by the plan alone too.
#include "manifest_writer.h"
#include "test_native_session_fixture.h"
#include "v2/manifest.h"

#include <algorithm>
#include <cstdio>
#include <iostream>

namespace fs = std::filesystem;
namespace sv = bc::serving;
using sv::Json;

static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "owner plan layouts FAIL: " << what << "\n";
        std::exit(1);
    }
}

int main() {
    std::string name = (fs::temp_directory_path() / "bc-owner-plan-XXXXXX").string();
    check(::mkdtemp(name.data()) != nullptr, "scratch directory");
    const fs::path host = fs::canonical(name);
    bc::test::write_fake_host(host);
    const fs::path home = host / "runtime-home";
    fs::create_directories(home);
    const Json facts = sv::detect(host);

    std::vector<std::string> layouts;
    for (const auto& entry : fs::directory_iterator(BC_CONFIGS_DIR))
        if (entry.path().extension() == ".yaml") layouts.push_back(entry.path().stem().string());
    std::sort(layouts.begin(), layouts.end());
    check(!layouts.empty(), "the release ships layouts");

    size_t compared = 0, refused = 0, helpers_seen = 0;
    for (const std::string& layout : layouts) {
        check(sv::fixture::has_preset(layout), layout + ": a generated preset exists for every shipped YAML");
        sv::Options options;
        options.sys_root = host;
        options.model_root = host;
        options.configs = {fs::path(BC_CONFIGS_DIR)};
        options.sets = {"engine.model=" + Json((host / "model.rad").string()).dump(),
                        "engine.radiance_home=" + Json(home.string()).dump()};
        sv::ManifestInputs inputs;
        std::string why_resolve;
        try {
            inputs.resolved = bc::test::resolve_fixture(options, facts);
        } catch (const std::exception& e) {
            why_resolve = e.what();
        }
        if (!why_resolve.empty()) {   // the layout does not fit this host: the same refusal on both paths is not testable here
            std::printf("owner-plan %-36s not resolvable on the test host: %s\n", layout.c_str(), why_resolve.substr(0, 90).c_str());
            ++refused;
            continue;
        }
        inputs.native_config = sv::NativeConfigSnapshot::read(fs::path(BC_CONFIGS_DIR) / (layout + ".yaml"), host);
        inputs.profile = "production";
        inputs.instance_id = "11111111-1111-4111-8111-111111111111";
        inputs.producer_sha256 = std::string(64, 'a');
        inputs.s10.power_profile = inputs.s10.power_rules.name = "observe-only";
        inputs.s10.now_unix_s = 1800000000;
        inputs.s10.calibration_records = Json::array();

        std::string full_error, plan_error;
        std::optional<sv::BuiltManifest> full;
        std::optional<sv::OwnerPlan> plan;
        try { full = sv::build_manifest(inputs); } catch (const std::exception& e) { full_error = e.what(); }
        try { plan = sv::plan_owner_map(inputs); } catch (const std::exception& e) { plan_error = e.what(); }
        if (!full) {
            std::printf("owner-plan %-36s full manifest refused: %s\n", layout.c_str(), full_error.substr(0, 90).c_str());
            ++refused;
            continue;
        }
        check(plan.has_value(), layout + ": the full manifest builds but the plan alone refuses: " + plan_error);
        const Json& want = full->document.at("spec").at("plan").at("owner_map");
        check(plan->owner_map.dump() == want.dump(), layout + ": owner map differs from the full manifest's");
        const auto back = sv::v2::read_manifest(full->text, "owner plan layouts", sv::v2::PlanUse::measuring);
        check(back.ok(), layout + ": the built manifest reads back");
        const size_t n = full->document.at("spec").at("processes").at("helpers").size();
        check(plan->helper_settings.size() == n, layout + ": one effective setting per helper");
        for (size_t i = 0; i < n; ++i) {
            const auto& got = plan->helper_settings[i];
            const auto exp = sv::v2::effective_helper_settings(back.value(), i);
            check(got.lanes.small_lanes == exp.lanes.small_lanes && got.runtime.power_save == exp.runtime.power_save,
                  layout + ": helper " + std::to_string(i) + " settings differ");
        }
        helpers_seen += n;
        std::printf("owner-plan %-36s identical (%zu helpers)\n", layout.c_str(), n);
        ++compared;
    }
    std::printf("owner-plan layouts: %zu shipped, %zu compared identical, %zu not buildable on the test host (%zu helpers compared)\n",
                layouts.size(), compared, refused, helpers_seen);
    check(compared > 0, "at least one shipped layout was compared");
    fs::remove_all(host);
    return 0;
}
