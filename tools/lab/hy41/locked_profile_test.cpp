#include "locked_profile.h"
#include <iostream>
namespace {
using namespace bc::serving::hy41;

Json gpu(std::string name, int ordinal, std::string arch, int free = 16350) {
    return {{"bdf", name}, {"hip_ordinal", ordinal}, {"arch", arch},
            {"vram_available_mib", free}, {"vram_total_mib", 16368}};
}
void test_roles() {
    const Json inventory = Json::array({gpu("X", 0, "gfx1100"), gpu("B", 1, "gfx1030"),
                                      gpu("Y", 2, "gfx1100"), gpu("A", 3, "gfx1201")});
    const std::vector<std::string> tensor{"A", "X", "Y"};
    const auto run = [&](const Json& gpus, const std::vector<std::string>& ranks) {
        return admission(gpus, ranks, "gfx1030", 16300);
    };
    const auto env = run(inventory, tensor);
    require(env.at("ROCR_VISIBLE_DEVICES") == "3,0,2,1", "unexpected rank order");
    require(env.at("HIP_VISIBLE_DEVICES") == "0,1,2,3", "unexpected logical order");
    const auto pair = run(inventory, {"Y", "A"});
    require(pair.at("ROCR_VISIBLE_DEVICES") == "2,3,1" && pair.at("HIP_VISIBLE_DEVICES") == "0,1,2",
            "role mapping assumed a fixed tensor world");
    const auto refuse = [&](Json gpus, const std::vector<std::string>& ranks) {
        try {
            run(gpus, ranks);
        } catch (const std::exception&) {
            return;
        }
        throw std::logic_error("admitted invalid roles");
    };
    refuse(inventory, {"X", "A", "X"});
    refuse(inventory, {"X", "A", "C"});
    refuse(inventory, {"X", "A", "B"});
    refuse(inventory, {});
    Json gpus = inventory;
    gpus[1]["vram_available_mib"] = 16300;
    run(gpus, tensor);
    gpus[1]["vram_available_mib"] = 16299;
    refuse(gpus, tensor);
    gpus[1].erase("vram_available_mib");
    refuse(gpus, tensor);
    gpus = inventory;
    gpus[1]["hip_ordinal"] = 3;
    refuse(gpus, tensor);
    gpus = inventory;
    gpus.push_back(gpu("C", 4, "gfx1030"));
    refuse(gpus, tensor);
    gpus = inventory;
    gpus[1]["arch"] = "gfx1201";
    refuse(gpus, tensor);
    gpus = inventory;
    gpus[1]["bdf"] = "X";
    refuse(gpus, tensor);
}
void test_runtime(const char* file, const char* settings, const char* root) {
    std::ifstream input(file), policy(settings);
    const std::string yaml((std::istreambuf_iterator<char>(input)), {});
    const auto model = model_path(yaml, root);
    auto layout = bc::serving::parse_yaml(yaml, file);
    const Json invalid_layouts = {{"tp", 2}, {"max-num-seqs", fourth::batch + 1},
                                         {"max-num-batched-tokens", fourth::row_limit + 1}};
    for (const auto& [field, value] : invalid_layouts.items()) {
        auto bad = layout;
        (*bad.at("models").begin())[field] = value;
        try { model_path(bad.dump(), root); }
        catch (const std::runtime_error&) { continue; }
        throw std::logic_error("unsupported shape accepted");
    }
    fourth::Directory directory;
    std::ifstream stream(model, std::ios::binary);
    std::vector<uint64_t> offsets;
    require(directory.read(stream) && directory.ram(offsets), "valid model refused");
    const auto entry = std::find_if(directory.entries.begin(), directory.entries.end(),
                                    [](const auto& e) { return e.expert >= 0; });
    require(entry != directory.entries.end(), "no experts");
    const auto original = *entry;
    entry->shape[1]--;
    require(!directory.ram(offsets), "bad expert shape accepted");
    *entry = original;
    entry->slot = 7;
    require(!directory.ram(offsets), "bad slot accepted");
    *entry = original;
    directory.planes.at(entry->plane_first).bytes--;
    require(!directory.ram(offsets), "bad code plane accepted");
    layout["x-bigcherry"]["power"]["profile"] = "different-runtime-profile";
    layout["models"]["hy41"]["kv-cache-tokens"] = 8192;
    layout["models"]["hy41"]["max-num-seqs"] = 1;
    require(model_path(layout.dump(), root) == model, "settings changed the selected weights");
    auto cfg = Json::parse(policy);
    const auto before = placement(cfg);
    require(!before.count("HY41_VERIFY_ROW_PCT"), "unexpected verification override");
    require(!before.count("HY41_IDLE_BATCH_US") && !before.count("HY41_PROMPT_MIN_ROWS") &&
            !before.count("RADIANCE_PROFILE_EVERY"), "unexpected lab overrides");
    auto burst = cfg;
    burst["idle_batch_us"] = 1800;
    burst["prompt_min_rows"] = 128;
    burst["profile_every"] = 4;
    const auto options = placement(burst);
    require(options.at("HY41_IDLE_BATCH_US") == "1800" && options.at("HY41_PROMPT_MIN_ROWS") == "128" &&
            options.at("RADIANCE_PROFILE_EVERY") == "4", "lost lab controls");
    for (int rows : {25, 257}) {
        burst["prompt_min_rows"] = rows;
        require(placement(burst).at("HY41_PROMPT_MIN_ROWS") == std::to_string(rows), "prompt bound");
    }
    for (const auto& invalid : Json::array({Json{{"idle_batch_us", -1}}, Json{{"idle_batch_us", 5001}},
                                             Json{{"prompt_min_rows", 24}}, Json{{"prompt_min_rows", 258}}, Json{{"profile_every", 0}}})) {
        auto trial = cfg;
        trial.update(invalid);
        try { placement(trial); }
        catch (const std::exception&) { continue; }
        throw std::logic_error("invalid lab setting accepted");
    }
    for (int price : {1, 12, 100}) {
        auto trial = cfg;
        trial["verify_row_pct"] = price;
        require(placement(trial).at("HY41_VERIFY_ROW_PCT") == std::to_string(price),
                "lost verification price");
    }
    for (const auto& price : Json::array({-1, 0, 101, 4.5, "12", true, nullptr})) {
        auto trial = cfg;
        trial["verify_row_pct"] = price;
        try { placement(trial); }
        catch (const std::runtime_error&) { continue; }
        throw std::logic_error("admitted invalid verification price");
    }
    require(before.at("HY41_BROADCAST") == "0" && before.at("HY41_WINDOW") == "0" &&
            before.at("HY41_PAIRS") == "0", "unexpected baseline attention split");
    for (int share : {0,8,16}) for (int pairs = 0; pairs <= 3; ++pairs) {
        auto trial = cfg;
        trial["attention"] = {{"broadcast",true},{"window_heads",share},{"layer_pairs",pairs}};
        const auto env = placement(trial);
        require(env.at("HY41_BROADCAST") == "1" && env.at("HY41_WINDOW") == std::to_string(share) &&
                env.at("HY41_PAIRS") == std::to_string(pairs), "lost attention settings");
        const hy41_attention::Plan part{1,share,0,pairs};
        int head = 0;
        for (int r = 0; r < 3; ++r) {
            require(part.first(r) == head && part.heads(r)%8 == 0, "overlapping or missing heads");
            head += part.heads(r);
        }
        require(head == 64, "wrong total head count");
        int owned[3]{};
        for (int l = 0; l < 42; ++l) {
            const int owner = part.owner(l);
            require(owner >= 0 && owner < 3 && (!owner || (l%4 == 1 && l <= 21)),
                    "moved a window or a draft tap");
            owned[owner]++;
        }
        require(owned[1] == pairs && owned[2] == pairs, "layer ownership");
    }
    for (int share : {8,16}) {
        auto trial = cfg;
        trial["attention"] = {{"projection_heads", share}};
        const auto env = placement(trial);
        require(env.at("HY41_PROJECTION") == std::to_string(share) &&
                env.at("HY41_WINDOW") == "0" && env.at("HY41_PAIRS") == "0",
                "projection requested duplicate KV rows");
    }
    {
        auto trial = cfg;
        trial["attention"] = {{"gate_rows", 8}};
        require(placement(trial).at("HY41_GATE_ROWS") == "8", "gate row limit lost");
    }
    for (const auto& bad : Json::array({Json{{"gate_rows",17}}, Json{{"gate_rows",-1}},
              Json{{"gate_rows",8},{"projection_heads",8}}, Json{{"gate_rows",1},{"window_heads",16}},
              Json{{"projection_heads",4}}, Json{{"broadcast",1}}, Json{{"window_heads",7}},
              Json{{"layer_pairs",4}}, Json{{"window_heads",24}}, Json{{"window_head",8}},
              Json{{"projection_heads",8},{"window_heads",8}}, Json{{"layer_pairs",-1}}, nullptr})) {
        auto trial = cfg;
        trial["attention"] = bad;
        try { placement(trial); }
        catch (const std::exception&) { continue; }
        throw std::logic_error("invalid attention plan accepted");
    }
    require(pool_limit(cfg, 1024, 4096) == 2560, "missing staging allowance");
    cfg["host_staging_mib"] = 128;
    require(pool_limit(cfg, 1024, 4096) == 1152 && pool_limit(cfg, 1024, 1050) == 1050,
            "staging ignored runtime policy or available memory");
    for (const auto& bad : Json::array({-1, 3.5, "128", nullptr})) {
        auto invalid = cfg;
        invalid["host_staging_mib"] = bad;
        try { pool_limit(invalid, 0, 4096); }
        catch (const std::runtime_error&) { continue; }
        throw std::logic_error("invalid staging size accepted");
    }
    const Json facts = {{"gpus", Json::array({gpu("X", 0, "gfx1100"), gpu("B", 1, "gfx1030"),
                                             gpu("Y", 2, "gfx1100"), gpu("A", 3, "gfx1201")})}};
    const auto home = fs::path(root) / "dev/radiance_home";
    const auto first = launch(home, {"A", "X", "Y"}, facts, yaml, root);
    const auto second = launch(home, {"A", "Y", "X"}, facts, layout.dump(), root);
    require(first.at("ROCR_VISIBLE_DEVICES") == "3,0,2,1" && second.at("ROCR_VISIBLE_DEVICES") == "3,2,0,1",
            "launch ignored native rank order");
    require(first.at("HY41_EXPERT_COUNTS") == before.at("HY41_EXPERT_COUNTS"), "launch ignored split");
    cfg["experts_per_rank"] = {160, 180, 172};
    cfg["hardware_queues"] = 6;
    cfg["cold_experts_per_layer"] = {20, 45, 47};
    cfg["owner_pinned_per_layer"] = 74;
    cfg["pressure_step"] = 48;
    cfg["donor_mib"] = 512;
    const auto after = placement(cfg);
    require(before.at("GPU_MAX_HW_QUEUES") == "4" && after.at("GPU_MAX_HW_QUEUES") == "6" &&
            after.at("HY41_EXPERT_COUNTS") == "160,180,172", "stale device settings");
    for (const char* invalid : {"", "256,256", "256,128,124", "0,256,256", "160,178,174",
                                "160,180,172,", "160,180,172a", "160,180,-172", "260,128,124"})
        require(!hy41_split::parse(invalid).valid(), "admitted invalid split");
    require(before.at("HY41_COLD_1") == "39" && after.at("HY41_COLD_1") == "45" &&
            after.at("HY41_COLD_2") == "47" && after.at("HY41_OWNER_CAPACITY") == "20" &&
            after.at("HY41_FOURTH_FLOOR") == "20" && after.at("HY41_OWNER_HOT") == "74" &&
            after.at("HY41_DONOR_MIB") == "512" && after.at("HY41_FOURTH_STEP") == "48", "stale placement");
    for (const auto& invalid : {Json{21,46,46}, Json{30,39,0}, Json{34,39}, Json{0,97,1}, Json{20,39.5,39.5}}) {
        cfg["cold_experts_per_layer"] = invalid;
        try {
            placement(cfg);
        } catch (const std::exception&) {
            continue;
        }
        throw std::logic_error("admitted invalid expert bank");
    }
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 4) throw std::logic_error("expected layout, placement and model root");
    test_runtime(argv[1], argv[2], argv[3]);
    test_roles();
    std::cout << "PASS runtime layout and native expert role admission\n";
}
