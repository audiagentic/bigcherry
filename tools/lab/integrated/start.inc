        std::vector<int> extra{inputs.admission->descriptor()};
        if (!plan_.helpers.empty()) {
            if (quality || plan_.helpers.size()!=2 || typed.value().bdfs.size()!=1 || keeping_) throw PlanFailed("ENG32: unsupported mode");
            std::string visible=engine_env.at("ROCR_VISIBLE_DEVICES");
            std::string logical=engine_env.at("HIP_VISIBLE_DEVICES");
            const auto nr=typed.value().bdfs.size();
            for (const auto& h:plan_.helpers) {
                if(!h.settings) throw PlanFailed("ENG32: missing helper settings");
                const auto id=h.runtime.at("ROCR_VISIBLE_DEVICES");
                visible+=","+id;
                logical+=","+std::to_string(nr+extra.size()-1);
                extra.push_back(h.settings->descriptor());
            }
            engine_env["ROCR_VISIBLE_DEVICES"]=visible;
            engine_env["HIP_VISIBLE_DEVICES"]=logical;
            engine_env["GPU_MAX_HW_QUEUES"]="16";
            argv.push_back("--eng32");
            argv.push_back(std::to_string(nr));
            for (size_t i=1;i<extra.size();++i)argv.push_back(std::to_string(extra[i]));
        }
