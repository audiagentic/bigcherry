    // No more requests. Land the outstanding batch without starting ordinary writeback.
    auto& cache = ranks_[0]->prefix;
    if (pump_) pump_->saving = true;
    if (pump_ && !pump_->copy.empty()) flush_copies();
    PrefixCache::SaveSnapshot source;
    if (cache.prepare_save(id, ck_store_.mem_arena(), &source, nullptr, true) != RAD_OK) return;
    bc::kv_cache::SaveFile file(cfg_, source, ranks_[0]->tiers.host_capacity(), true);
    if (!file.view.ents.empty()) {
        cache.begin_save_copies(file.view);
        if (pump_) while (flush_copies()) {}
    }
    if (pump_) pump_->saving = false;
    const auto copied = rad_mono_ns();
    PrefixCache::FileStats st{};
    const int rc = cache.bind_save_copies(file.view) ? file.write(&st) : RAD_E_IO;
    file.report(rc, st.bytes, t0, copied);
    if (rc != RAD_OK) return;
