// Included once from the experimental core declaration hook. Plugins ask for
// one label table per declaration. They own the destination for its lifetime.
#pragma once
#include "bc_serving_managed.h"
#include "engine_admission.h"
#include "expert_recording.h"
#include <rad_expert_split.h>
#include <cstdio>

extern "C" bool bc_expert_order_requested() {
    const auto* a = bc_serving_managed_admission();
    return a && a->expert_order.has_value();
}

extern "C" int bc_expert_order(RadBuilder* builder, const RadModelMeta* meta, const RadBuildCtx* ctx,
                               const int64_t* widths, int64_t layers, int64_t experts, int32_t* labels) {
    if (!bc_expert_order_requested()) return 0;
    if (!builder || !meta || !ctx || !widths || !labels || !meta->arch_id || !meta->name ||
        layers < 1 || layers != meta->n_layers || experts < 1 || experts != meta->n_expert ||
        !ctx->expert_split || ctx->world_size < 2)
        return RAD_E_INVAL;
    try {
        std::vector<int64_t> slots(ctx->world_size);
        for (int r = 0; r < ctx->world_size; ++r) {
            int64_t base = 0;
            bool given = false;
            if (!rad_expert_split(experts, ctx->world_size, r, 2, ctx->expert_split, &slots[r], &base, &given) || !given)
                return RAD_E_INVAL;
        }
        const auto order = bc::serving::expert_recording(*bc_serving_managed_admission()->expert_order,
            meta->arch_id, meta->name, std::vector<int64_t>(widths, widths + layers), slots);
        for (size_t l = 0; l < order.labels.size(); ++l) {
            const auto& row = order.labels[l];
            if (row.empty()) continue;
            if (row.size() != static_cast<size_t>(experts)) return RAD_E_INVAL;
            std::copy(row.begin(), row.end(), labels + l * experts);
        }
        if (!ctx->rank && !ctx->shape_probe)
            for (int r = 0; r < ctx->world_size; ++r)
                std::fprintf(stderr, "expert-order rank %d recorded selections %llu -> %llu\n", r,
                             (unsigned long long)order.before[r], (unsigned long long)order.after[r]);
        static_cast<rad::Builder*>(builder)->bc_order_used = true;
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expert-order refused: %s\n", e.what());
        return RAD_E_INVAL;
    }
}
