        if (sp.greedy || !sp.top_k || sp.top_k > 32 || sp.n_drawn || T > 4) return fail("probe: unsupported sampler");
        struct Record {
            int ids[4][32], picks[33][4], query[4];
            float prob[33][4];
        };
        Record* device = nullptr;
        Record host{};
        const auto check = [](cudaError_t s) { if (s != cudaSuccess) std::abort(); };
        check(cudaMalloc((void**)&device, sizeof(Record)));
        check(cudaMemsetAsync(device, 0, sizeof(Record), stream_));
        auto params = sp;
        params.n_top = 32;
        params.top_ids = &device->ids[0][0];
        auto replay = [&](int i, const int* query) {
            hk::sample_tokens_probe(logits_, T, kVocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, params,
                                    device->picks[i], query, T, device->prob[i], stream_);
        };
        replay(32, pick_dev_);
        params.n_top = 0;
        params.top_ids = nullptr;
        for (int i = 0; i < sp.top_k; ++i) {
            check(cudaMemcpy2DAsync(device->query, sizeof(int), &device->ids[0][i], 32 * sizeof(int), sizeof(int), T,
                                    cudaMemcpyDeviceToDevice, stream_));
            replay(i, device->query);
        }
        check(cudaMemcpyAsync(&host, device, sizeof(Record), cudaMemcpyDeviceToHost, stream_));
        check(cudaStreamSynchronize(stream_));
        check(cudaFree(device));
        for (int t = 0; t < T; ++t) {
            std::fprintf(stderr, "DRAW %lld %d %d %llu %llu %d %d %a", (long long)r.pos, T, t,
                         (unsigned long long)sp.seed, (unsigned long long)sp.counter + t, r.tokens[t], h_picks_[t],
                         (double)host.prob[32][t]);
            if (host.picks[32][t] != h_picks_[t]) std::abort();
            for (int i = 0; i < sp.top_k; ++i) {
                if (host.picks[i][t] != h_picks_[t]) std::abort();
                if (host.ids[t][i] >= 0) std::fprintf(stderr, " %d:%a", host.ids[t][i], (double)host.prob[i][t]);
            }
            std::fprintf(stderr, "\n");
        }
