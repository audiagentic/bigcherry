// The plan-time expert-split check: the engine's own grammar, refused before the engine loads.
#include "expert_split.h"
#include "expert_recording.h"
#include "expert_input.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using bc::serving::expert_split_refusal;

static void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "expert_split_test: %s\n", what); std::exit(1); }
}
static bool refused_with(const std::string& list, int tp, int64_t experts, const char* fragment) {
    return expert_split_refusal(list, tp, experts).find(fragment) != std::string::npos;
}

static void test_expert_order() {
    using bc::serving::balance_experts;
    const std::vector<uint64_t> use{5, 10, 20, 10, 0, 5};
    const std::vector<int64_t> slots{2, 3, 1};
    const auto order = balance_experts(use, slots);
    expect(order.before == std::vector<uint64_t>{15, 30, 5}, "original use by rank");
    expect(order.after == std::vector<uint64_t>{20, 20, 10}, "skip a full rank, break ties by rank");
    expect(order.checkpoint_id == std::vector<int32_t>{2, 4, 1, 0, 5, 3}, "rank windows and deterministic IDs");
    const auto weighted = balance_experts({9, 8, 6, 2, 1}, {3, 2});
    expect(weighted.after == std::vector<uint64_t>{16, 10} &&
           weighted.checkpoint_id == std::vector<int32_t>{0, 2, 4, 1, 3},
           "measure use per place against the entire split");
    const auto tie = balance_experts({9, 6, 4, 2, 1}, {3, 2});
    expect(tie.checkpoint_id == std::vector<int32_t>{0, 2, 4, 1, 3},
           "9/3 and 6/2 tie, so rank zero goes first");
    const auto cross = balance_experts({1ULL << 63, 1ULL << 61, 2, 1, 0}, {3, 2});
    expect(cross.checkpoint_id == std::vector<int32_t>{0, 3, 4, 1, 2},
           "the comparison must not wrap the product of two and 2^63");
    const auto wide = balance_experts({1ULL << 54, (1ULL << 54) + 1, 1, 0}, {2, 2});
    expect(wide.checkpoint_id == std::vector<int32_t>{1, 3, 0, 2}, "integer heat above double precision");

    auto rejects = [](std::vector<uint64_t> heat, std::vector<int64_t> size) {
        try { balance_experts(heat, size); }
        catch (const std::invalid_argument&) { return true; }
        catch (const std::overflow_error&) { return true; }
        return false;
    };
    expect(rejects({1}, {1, 1}) && rejects({1, 2, 3}, {1, 1}) && rejects({1, 1}, {0, 2}) &&
           rejects({0, 0}, {1, 1}) && rejects({UINT64_MAX, 1}, {1, 1}), "reject invalid counts and splits");
}

static void test_recording() {
    using Json = nlohmann::json;
    const auto snapshot = Json::parse(R"({
        "format":"radiance-expert-stats/1","final":true,"model":"fixture","arch":"fixture-arch",
        "tp":2,"n_layers":3,"n_trunk_layers":3,"n_experts":4,"layer_experts":[4,0,4],
        "ranks":{"credited":[2,2],"unmapped":[0,0],"unclassified":[0,0],"dropped":[0,0]},
        "map":["container","none","container"],"counts":{"decode":[[2,1,0,7],[],[1,1,1,1]]},
        "selections":{"decode":[10,0,4]}})");
    auto read = [](const Json& input) {
        return bc::serving::expert_recording(input, "fixture-arch", "fixture", {4,0,4}, {2,2});
    };
    auto raw = snapshot;
    raw["model_digest"] = "artifact";
    raw["uptime"] = 12.25;
    const auto bytes = raw.dump();
    const auto hash = bc::serving::sha256_hex(bytes);
    using bc::serving::frozen_expert_input;
    const auto frozen = frozen_expert_input(bytes, hash, "artifact");
    expect(frozen == snapshot, "only integer decode data reaches the admission");
    auto rejects = [](const std::string& text, const std::string& digest, const std::string& model) {
        try { frozen_expert_input(text, digest, model); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    const auto duplicate = R"({"final":false,)" + bytes.substr(1);
    expect(rejects(duplicate, bc::serving::sha256_hex(duplicate), "artifact") &&
           rejects(bytes + " ", hash, "artifact") && rejects(bytes, hash, "other"),
           "duplicate keys, changed recording or different model artifact");
    const auto plan = read(frozen);
    expect(plan.labels == std::vector<std::vector<int32_t>>{{3,2,0,1},{},{0,2,1,3}}, "layer orders");
    expect(plan.before == std::vector<uint64_t>{5,9} && plan.after == std::vector<uint64_t>{9,5},
           "sum observed use across layers, including dense gaps");
    for (const auto& mutation : std::vector<std::pair<std::string, Json>>{
             {"/arch","other"}, {"/model","other"}, {"/final",false}, {"/n_trunk_layers",2},
             {"/layer_experts/2",3}, {"/n_experts",8}, {"/map/0","rank"},
             {"/counts/decode/0/2",-1}, {"/counts/decode/0/1",1.5}, {"/selections/decode/0",9},
             {"/ranks/dropped/0",1}, {"/ranks/credited/1",0}, {"/counts/decode/0",Json::array()}}) {
        Json bad = snapshot;
        bad[Json::json_pointer(mutation.first)] = mutation.second;
        bool refused = false;
        try { read(bad); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, mutation.first.c_str());
    }
}

int main() {
    test_recording();
    test_expert_order();
    expect(expert_split_refusal("128,128", 2, 256).empty(), "an even TP2 split is accepted");
    expect(expert_split_refusal("96,96,64", 3, 256).empty(), "an uneven TP3 split is accepted");
    expect(expert_split_refusal("108,84,108,84", 4, 384).empty(), "the engine's own example is accepted");
    expect(refused_with("", 2, 256, "empty"), "an empty list is refused");
    expect(refused_with("256", 1, 256, "width 2 or more"), "a split on one rank is refused");
    expect(refused_with("128,128", 3, 256, "has 2 counts, the layout has 3"), "a count per rank is required");
    expect(refused_with("128,126", 2, 256, "sums to 254"), "the sum must be the model's experts");
    expect(refused_with("127,129", 2, 256, "multiple of 2"), "odd shares are refused");
    expect(refused_with("256,0", 2, 256, "positive multiple"), "an empty rank is refused");
    expect(refused_with("128;128", 2, 256, "not a comma-separated"), "a bad separator is refused");
    expect(refused_with("a,b", 2, 256, "not a comma-separated"), "non-numbers are refused");
    expect(!expert_split_refusal("128,128", 2, 252).empty(), "a model with other experts refuses a list for 256");
    expect(expert_split_refusal("3,5", 2, 8, 1).empty(), "a step of 1 accepts odd shares");
    std::puts("expert_split_test: OK");
    return 0;
}
