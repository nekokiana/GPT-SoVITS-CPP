#include "internal.hpp"
#include <set>
#include <sstream>
namespace {
struct Random {
    uint32_t state;
    double next() {
        uint32_t t = state += 0x6d2b79f5u;
        t = (t ^ (t >> 15)) * (t | 1);
        t ^= t + (t ^ (t >> 7)) * (t | 61);
        return ((t ^ (t >> 14)) + .5) / 4294967296.;
    }
    F noise(int n, double scale = 1) {
        F out(n);
        for (int i = 0; i < n; i += 2) {
            double r = sqrt(-2 * log(next())) * scale, a = 6.283185307179586 * next();
            out[i] = r * cos(a);
            if (i + 1 < n)
                out[i + 1] = r * sin(a);
        }
        return out;
    }
    int sample(F s, set<int> &seen, int step, const J &o) {
        require(s.size() == 1025, "Bad GPT logits");
        if (step < 11)
            s.pop_back();
        double penalty = o.at("repetition"), temp = o.at("temperature"), p = o.at("topP");
        if (penalty > 0)
            for (int id : seen)
                if (unsigned(id) < s.size())
                    s[id] *= s[id] < 0 ? penalty : 1 / penalty;
        for (float v : s)
            require(isfinite(v), "Non-finite GPT output");
        I rank(s.size());
        iota(rank.begin(), rank.end(), 0);
        stable_sort(rank.begin(), rank.end(), [&](int a, int b) { return s[a] > s[b]; });
        int best = rank[0], limit = o.at("topK");
        double peak = s[best];
        if (best == 1024 || limit == 1 || !temp || !p)
            return best;
        if (p < 1) {
            double total = 0, mass = 0;
            for (float x : s)
                total += exp(x - peak);
            for (int i = 0; i < limit; i++)
                if ((mass += exp(s[rank[i]] - peak)) > total * p) {
                    limit = max(1, i);
                    break;
                }
        }
        double maximum = -INFINITY;
        for (int i = 0; i < limit; i++) {
            double score = (s[rank[i]] - peak) / temp - log(-log(next()));
            if (score > maximum) {
                maximum = score;
                best = rank[i];
            }
        }
        return best;
    }
};
// Each decoded token adds one column to the 24-layer KV tensor. Giving the arena
// a slightly larger output every step keeps many obsolete allocations alive.
// Alternate two device buffers and expose only the exact contiguous shape to ORT.
struct KeyValues {
    Ort::Allocator allocator{nullptr};
    Ort::Value buffer{nullptr};
    int capacity = 0;
    Ort::Value view(gsv_engine &e, int columns) {
        Ort::MemoryInfo memory("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
        constexpr size_t stride = 24 * 2 * 16 * 32;
        if (capacity < columns) {
            capacity = (columns + 127) / 128 * 128;
            buffer = Ort::Value{nullptr};
            e.guardMemory(capacity * stride * sizeof(float));
            allocator = Ort::Allocator(e.session("gpt"), memory);
            const int64_t count = capacity * stride;
            buffer = Ort::Value::CreateTensor<float>(allocator, &count, 1);
        }
        const int64_t dims[] = {24, 2, 16, columns, 32};
        return Ort::Value::CreateTensor<float>(memory, buffer.GetTensorMutableData<float>(),
                                               columns * stride, dims, 5);
    }
};
I generate(gsv_engine &e, const Features &ref, const Features &target, const I &prompt,
           Random &rng) {
    I tokens, ids = ref.phones;
    ids.insert(ids.end(), target.phones.begin(), target.phones.end());
    int text = ids.size(), n = text + prompt.size();
    require(text <= 4000 && n <= 4400, "Too many phones");
    // Prefill materializes a square mask, attention and a 24-layer KV cache.
    e.guardMemory(4ULL * n * (17ULL * (n + 1) + 24 * 2 * 512));
    I positions(n);
    iota(positions.begin(), positions.begin() + text, 0);
    iota(positions.begin() + text, positions.end(), 4000);
    for (int t : prompt)
        ids.push_back(t + 732);
    F b = ref.bert;
    b.insert(b.end(), target.bert.begin(), target.bert.end());
    b.resize(n * 1024);
    T bert(std::move(b), {n, 1024});
    KeyValues cache[2];
    const bool bindPresent = e.cudaBinding();
    T past(F(24 * 2 * 16 * 32), {24, 2, 16, 1, 32}), input = vec(ids), pos = vec(positions);
    set<int> seen(prompt.begin(), prompt.end());
    for (int step = 0; step < 1500; step++) {
        int rows = step ? 1 : n, cols = n + 1 + step;
        Map out;
        if (step && e.optsJson.at("cudaGraph").get<bool>() && cols <= gsv_engine::graphWindow) {
            out = e.decodeStep(input.i()[0], pos.i()[0], past, cols - 1, step == 1);
        } else {
            F mask(rows * cols);
            for (int r = 0; r < rows; r++) {
                mask[r * cols] = -10000;
                if (!step)
                    fill(mask.begin() + r * cols + 1 + max(text, r + 1),
                         mask.begin() + (r + 1) * cols, -10000);
            }
            T m(std::move(mask), {rows, cols});
            e.reclaim = step > 0 && step % 24 == 0;
            Ort::Value present = bindPresent ? cache[step % 2].view(e, cols) : Ort::Value{nullptr};
            out = e.run("gpt",
                        {{"ids", &input},
                         {"positions", &pos},
                         {"bert", &bert},
                         {"mask", &m},
                         {"past", &past}},
                        bindPresent ? &present : nullptr);
            e.reclaim = false;
        }
        int t = rng.sample(out.at("logits").f(), seen, step, e.optsJson);
        if (t == 1024)
            break;
        tokens.push_back(t);
        seen.insert(t);
        past = std::move(out.at("present"));
        input = vec({t + 732});
        pos = vec({4000 + int(prompt.size()) + step});
        if (!step)
            bert = T(F(1024), {1, 1024});
    }
    return tokens;
}
F columns(const F &x, int c, int start, int len) {
    int stride = x.size() / c;
    require(start >= 0 && len >= 0 && start + len <= stride, "Invalid audio slice");
    F y(c * len);
    for (int i = 0; i < c; i++)
        copy_n(x.begin() + i * stride + start, len, y.begin() + i * len);
    return y;
}
F join(const F &a, const F &b, int c) {
    int x = a.size() / c, y = b.size() / c;
    F out(c * (x + y));
    for (int i = 0; i < c; i++) {
        auto p = out.begin() + i * (x + y);
        copy_n(a.begin() + i * x, x, p);
        copy_n(b.begin() + i * y, y, p + x);
    }
    return out;
}
F rolling(const F &a, const F &b, int c) {
    int x = a.size() / c, y = b.size() / c, n = min({32, x, y});
    return join(columns(a, c, 0, x - n), columns(b, c, y - n, n), c);
}
F encode(gsv_engine &e, const I &codes, const I &phones, T &ge, double speed, bool pro) {
    auto a = ints(codes), p = ints(phones);
    F x = e.run("encoder", {{"codes", &a}, {"phones", &p}, {"ge", &ge}}).at("encoded").f();
    int n = x.size() / 192;
    require(n > 0, "No acoustic frames");
    if (speed != 1) {
        int count = int(n / speed) + 1;
        F y(192 * count);
        for (int i = 0; i < count; i++) {
            double t = max(0., (i + .5) * n / count - .5);
            int j = int(t);
            double w = t - j;
            for (int c = 0; c < 192; c++)
                y[c * count + i] = x[c * n + j] * (1 - w) + x[c * n + min(n - 1, j + 1)] * w;
        }
        x = std::move(y);
        n = count;
    }
    if (pro)
        return x;
    auto encoded = tensor(std::move(x), 192);
    F m(2 * n);
    fill_n(m.begin(), speed == 1 ? 2 * n : min(2 * n, int(codes.size() * 4 / speed) + 1), 1);
    auto mask = tensor(std::move(m), 1);
    return e.run("bridge", {{"encoded", &encoded}, {"ge", &ge}, {"mask", &mask}})
        .at("features")
        .f();
}
// Separate state per guidance branch and acoustic chunk.
struct Branch {
    gsv_engine &e;
    T &cond;
    int front = 0;
    T indices, prev, residual;
    Branch(gsv_engine &e, T &c) : e(e), cond(c) {
        auto &o = e.optsJson;
        string mode = o["ditCache"];
        if (o["steps"] < 16 || mode == "off")
            return;
        front = o["ditFront"];
        if (front < 0)
            front = mode == "auto" ? 8 : stoi(mode.substr(1));
        int n = c.shape.at(1), stride = o["ditDownsample"];
        if (n % stride)
            stride = 1;
        I idx;
        for (int i = 0; i < n; i += stride)
            idx.push_back(i);
        indices = vec(idx);
        prev = T(F(idx.size() * 1024), {1, int64_t(idx.size()), 1024});
    }
    F velocity(T &x, int i) {
        auto &o = e.optsJson;
        T step = vec({i * 32 / o["steps"].get<int>()});
        T trunk = e.run("dit-trunk", {{"x", &x}, {"condition", &cond}}).at("out");
        auto blocks = [&](T a, int from, int to) {
            for (int k = from; k < to;) {
                int next = e.groupEnd(k, to);
                auto key = (next == k + 1 ? "dit-" : "dit-group-") + to_string(k);
                a = e.run(key, {{"x", &a}, {"step", &step}}).at("out");
                k = next;
            }
            return a;
        };
        T mid;
        const int warmup = o["ditWarmup"];
        const bool last = i + 1 == o["steps"].get<int>();
        if (front)
            ++e.total; // Preserve the ABI counter for all cache-enabled steps.
        // Only the last warmup sample can be the baseline for a later hit.
        if (front && warmup < o["steps"].get<int>() && i + 1 >= warmup) {
            T first = blocks(trunk, 0, front);
            auto diff = e.run(
                "cache-diff",
                {{"front", &first}, {"trunk", &trunk}, {"previous", &prev}, {"indices", &indices}});
            auto sub = [&](T &right) {
                return e.run("cache-sub", {{"left", &first}, {"right", &right}}).at("out");
            };
            bool hit = false;
            if (!residual.shape.empty() && i >= warmup) {
                const float drift = diff.at("drift").f().at(0);
                require(isfinite(drift), "Non-finite DiT cache drift");
                if (!e.eligible || drift < e.minDrift)
                    e.minDrift = drift;
                ++e.eligible;
                hit = drift < o["ditThreshold"].get<double>();
            }
            if (hit) {
                ++e.hits;
                mid = sub(residual);
            } else {
                mid = blocks(first, front, 22);
                if (!last) {
                    residual = sub(mid);
                    prev = std::move(diff.at("signal"));
                }
            }
        } else if (front) {
            // A user-selected boundary can split a fused group. Preserve that
            // exact sequence of graphs (and precision) during warmup as well.
            mid = blocks(blocks(std::move(trunk), 0, front), front, 22);
        } else
            mid = blocks(std::move(trunk), 0, 22);
        return e.run("dit-head", {{"x", &mid}, {"step", &step}}).at("out").f();
    }
};
F diffuse(gsv_engine &e, F features, const F &prompt, Random &rng, double startProgress,
          double weight) {
    int n = features.size() / 512, ref = prompt.size() / 100, steps = e.optsJson["steps"];
    e.guardMemory(4ULL * n * (16ULL * n + 4096));
    double cfg = e.optsJson["cfg"];
    T feat = tensor(std::move(features), 512),
      m = tensor(join(prompt, F((n - ref) * 100), 100), 100);
    auto cond = e.run("condition", {{"features", &feat}, {"mel", &m}});
    Branch positive(e, cond.at("positive"));
    unique_ptr<Branch> negative;
    if (cfg > 0)
        negative = make_unique<Branch>(e, cond.at("negative"));
    T x = tensor(rng.noise(n * 100, .875), 100);
    for (int c = 0; c < 100; c++)
        fill_n(x.f().begin() + c * n, ref, 0);
    for (int i = 0; i < steps; i++) {
        // The split model owns 22 CUDA arenas. Shrink unused blocks after the last pass.
        e.reclaim = i + 1 == steps && e.optsJson["profile"] == "standard";
        auto v = positive.velocity(x, i);
        F neg;
        if (cfg > 0)
            neg = negative->velocity(x, i);
        e.reclaim = false;
        e.progress = unsigned(startProgress + weight * (i + 1) / steps);
        require(v.size() == x.f().size() && (!cfg || v.size() == neg.size()), "Bad velocity");
        for (int c = 0; c < 100; c++)
            for (int j = c * n + ref; j < (c + 1) * n; j++)
                x.f()[j] += (v[j] + (cfg ? (v[j] - neg[j]) * cfg : 0)) / steps;
    }
    return columns(x.f(), 100, ref, n - ref);
}
F render(gsv_engine &e, F &x, T &ge, bool pro, Random &rng) {
    int channels = pro ? 192 : 100, frames = x.size() / channels, hop = pro ? 640 : 480,
        context = pro ? 48 : 16, limit = pro ? 256 : 384;
    F out, noise;
    if (pro)
        noise = rng.noise(x.size());
    for (int offset = 0; offset < frames;) {
        int start = max(0, offset - context), len = min(limit, frames - start), end = start + len;
        if (end < frames)
            end -= context;
        T a = tensor(columns(x, channels, start, len), channels);
        F wav;
        if (pro) {
            T z = tensor(columns(noise, channels, start, len), channels);
            wav = e.run("decoder", {{"encoded", &a}, {"ge", &ge}, {"noise", &z}}).at("audio").f();
        } else
            wav = e.run("vocoder", {{"mel", &a}}).at("audio").f();
        require(int(wav.size()) == len * hop, "Unexpected waveform length");
        out.insert(out.end(), wav.begin() + (offset - start) * hop,
                   wav.begin() + (end - start) * hop);
        offset = end;
    }
    return out;
}
} // namespace
F gsv_engine::infer(vector<Voice> &clips, bool &reused) {
    auto &o = optsJson;
    bool pro = o["version"] == "v2ProPlus";
    Random rng{o["seed"].get<uint32_t>()};
    double pause = o["pause"];
    vector<string> lines;
    istringstream stream(o["text"].get<string>());
    for (string s; getline(stream, s);)
        if (s.find_first_not_of(" \r\t") != string::npos)
            lines.push_back(s);
    require(!lines.empty() && lines.size() <= 64, "Expected 1 to 64 lines");
    string key = J::array({o["version"], o["targetLang"], lines, o["useG2pw"]}).dump();
    reused = o["freeze"].get<bool>() && history.key == key;
    History job = reused ? history : History{key, {}, {}};
    auto &clip = clips.front();
    I prompt;
    Features ref;
    vector<Features> targets;
    string transcript = o["prompt"];
    bool need = !pro || (!reused && !o["refFree"].get<bool>() &&
                         transcript.find_first_not_of(" \r\t") != string::npos);
    auto &saved = this->reference;
    auto cacheKey = J::array({transcript, o["promptLang"], o["useG2pw"], pause, need}).dump();
    referenceHit = saved.key == cacheKey && saved.clips.size() == clips.size() &&
                   equal(clips.begin(), clips.end(), saved.clips.begin(),
                         [](auto &a, auto &b) { return a.high == b.high && a.low == b.low; });
    if (need)
        ref = referenceHit ? saved.transcript : process(transcript, o["promptLang"]);
    if (!reused)
        for (auto &s : lines)
            targets.push_back(process(s, o["targetLang"]));
    if (o["lowMemory"].get<bool>())
        releaseSessions();
    if (referenceHit)
        prompt = saved.codes;
    else if (need) {
        F pcm = clip.low;
        pcm.resize(pcm.size() + int(32000 * pause));
        T input(std::move(pcm), {1, int64_t(clip.low.size() + int(32000 * pause))});
        auto ssl = run("hubert", {{"pcm", &input}}).at("ssl");
        prompt = run("prompt", {{"ssl", &ssl}}).at("codes").i();
        if (o["lowMemory"].get<bool>())
            releaseSessions();
    }
    progress = 13;
    for (auto &t : targets) {
        job.phones.push_back(t.phones);
        job.codes.push_back(generate(*this, ref, t, prompt, rng));
        progress = 13 + 32 * job.codes.size() / targets.size();
    }
    if (o["lowMemory"].get<bool>())
        releaseSessions();
    progress = 45;
    F bank(pro ? 80 * 256 : 100 * 641);
    ifstream file(paths.at("filters"), ios::binary);
    require(bool(file.read((char *)bank.data(), bank.size() * 4)), "Missing filter coefficients");
    F style(pro ? 1024 : 512);
    size_t begin = clips.size() > 1 ? 1 : 0;
    if (referenceHit)
        style = saved.style;
    else
        for (size_t i = begin; i < clips.size(); i++) {
            T spec = tensor(spectrum(clips[i].high, 2048, 640, 704), 704), sp;
            map<string, const T *> args = {{"spec", &spec}};
            if (pro) {
                F fb = speaker(clips[i].low, bank);
                int frames = fb.size() / 80;
                T f(std::move(fb), {1, frames, 80});
                sp = run("speaker", {{"fbank", &f}}).at("speaker_vector");
                sp.shape = {1, 20480};
                args["speaker"] = &sp;
            }
            auto v = run("reference", args).at("ge").f();
            require(v.size() == style.size(), "Bad reference shape");
            for (size_t k = 0; k < v.size(); k++)
                style[k] += v[k] / (clips.size() - begin);
        }
    if (o["lowMemory"].get<bool>())
        releaseSessions();
    T ge = tensor(style, style.size());
    F reference, conditioning;
    int count = 0;
    if (referenceHit) {
        reference = saved.features;
        conditioning = saved.conditioning;
        count = conditioning.size() / 100;
    } else if (!pro) {
        auto a = encode(*this, prompt, ref.phones, ge, 1, false), b = mel(clip.high, bank);
        int end = min(a.size() / 512, b.size() / 100);
        count = min(500, end);
        reference = columns(a, 512, end - count, count);
        conditioning = columns(b, 100, end - count, count);
    }
    if (!referenceHit)
        saved = {std::move(clips), cacheKey,  std::move(ref), std::move(prompt),
                 std::move(style), reference, conditioning};
    F out;
    for (size_t i = 0; i < lines.size(); i++) {
        checkpoint();
        guardMemory();
        double base = 50. + 48. * i / lines.size();
        progress = unsigned(base);
        F x = encode(*this, job.codes.at(i), job.phones.at(i), ge, o["speed"], pro);
        if (!pro) {
            F features = reference, m = conditioning, all;
            int chunk = min(640, 1000 - count), n = x.size() / 512;
            for (int start = 0; start < n; start += chunk) {
                auto section = columns(x, 512, start, min(chunk, n - start));
                double scale = 40. / (n * lines.size());
                auto next = diffuse(*this, join(features, section, 512), m, rng,
                                    base + scale * start, scale * min(chunk, n - start));
                all = join(all, next, 100);
                features = rolling(reference, section, 512);
                m = rolling(conditioning, next, 100);
            }
            x = std::move(all);
            for (float &v : x)
                v = (v + 1) * 7 - 12;
        }
        F audio = render(*this, x, ge, pro, rng);
        float peak = 0;
        for (float v : audio) {
            require(isfinite(v), "Invalid waveform");
            peak = max(peak, abs(v));
        }
        require(peak > 1e-6, "Silent output");
        for (float v : audio)
            out.push_back(v / max(1.f, peak));
        out.resize(out.size() + lround((pro ? 32000 : 48000) * pause));
        require(out.size() < 64000000, "Audio too long");
    }
    progress = 98;
    history = std::move(job);
    return out;
}
