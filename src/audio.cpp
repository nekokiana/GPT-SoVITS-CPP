#include "internal.hpp"
#include <complex>
namespace {
constexpr double pi = 3.141592653589793;
using C = complex<double>;
F resample(const F &pcm, int rate, int target) {
    if (rate == target)
        return pcm;
    F out(llround(double(pcm.size()) * target / rate));
    double scale = min(1., double(target) / rate);
    int radius = ceil(16 / scale);
    for (size_t i = 0; i < out.size(); i++) {
        double at = double(i) * rate / target, sum = 0, w = 0;
        for (int k = max(0, int(at) - radius + 1); k <= min(int(pcm.size()) - 1, int(at) + radius);
             k++) {
            double d = pi * (at - k) * scale,
                   weight = (abs(d) < 1e-9 ? 1 : sin(d) / d) * (.5 + .5 * cos(d / 16));
            sum += weight * pcm[k];
            w += weight;
        }
        out[i] = sum / w;
    }
    return out;
}
void fft(vector<C> &x) {
    int n = x.size();
    for (int i = 1, j = 0; i < n; i++) {
        int b = n / 2;
        for (; j & b; b >>= 1)
            j ^= b;
        j ^= b;
        if (i < j)
            swap(x[i], x[j]);
    }
    for (int len = 2; len <= n; len *= 2) {
        C rot = polar(1., -2 * pi / len);
        for (int i = 0; i < n; i += len) {
            C w = 1;
            for (int j = 0; j < len / 2; j++, w *= rot) {
                C a = x[i + j], b = w * x[i + j + len / 2];
                x[i + j] = a + b;
                x[i + j + len / 2] = a - b;
            }
        }
    }
}
} // namespace
Voice readWav(gsv_bytes b) {
    auto p = static_cast<const uint8_t *>(b.data);
    require(p && b.size >= 44 && b.size <= 50 * 1024 * 1024 && !memcmp(p, "RIFF", 4) &&
                !memcmp(p + 8, "WAVE", 4),
            "Expected WAV (max 50 MiB)");
    auto u16 = [&](size_t i) { return int(p[i]) + 256 * p[i + 1]; };
    auto u32 = [&](size_t i) { return uint32_t(u16(i)) + (uint32_t(u16(i + 2)) << 16); };
    int ch = 0, bits = 0, fmt = 0;
    uint32_t rate = 0;
    size_t start = 0, len = 0;
    for (size_t i = 12; i + 8 <= b.size;) {
        size_t n = u32(i + 4);
        require(n <= b.size - i - 8, "Truncated WAV");
        if (!memcmp(p + i, "fmt ", 4) && n >= 16) {
            fmt = u16(i + 8);
            ch = u16(i + 10);
            rate = u32(i + 12);
            bits = u16(i + 22);
        }
        if (!memcmp(p + i, "data", 4)) {
            start = i + 8;
            len = n;
        }
        i += 8 + n + (n & 1);
    }
    require(
        ch >= 1 && ch <= 8 && rate >= 8000 && rate <= 192000 &&
            ((fmt == 1 && (bits == 16 || bits == 24 || bits == 32)) || (fmt == 3 && bits == 32)),
        "Unsupported WAV format");
    int step = ch * bits / 8;
    size_t n = len / step;
    require(len % step == 0 && n >= 3 * rate && n <= 10 * rate,
            "Reference must be 3 to 10 seconds");
    F pcm(n);
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < ch; c++) {
            size_t k = start + i * step + c * bits / 8;
            float v;
            if (fmt == 3)
                memcpy(&v, p + k, 4);
            else if (bits == 16)
                v = int16_t(u16(k)) / 32768.f;
            else if (bits == 24)
                v = (int16_t(u16(k + 1)) * 256 + p[k]) / 8388608.f;
            else
                v = int32_t(u32(k)) / 2147483648.f;
            require(isfinite(v) && abs(v) <= 16, "Invalid PCM");
            pcm[i] += v / ch;
        }
    return {resample(pcm, rate, 16000), resample(pcm, rate, 32000)};
}
vector<uint8_t> wave(const F &pcm, int rate) {
    vector<uint8_t> out(44 + pcm.size() * 2);
    auto put = [&](int i, uint32_t v) {
        for (int j = 0; j < 4; j++)
            out[i + j] = v >> (8 * j);
    };
    memcpy(out.data(), "RIFF", 4);
    put(4, out.size() - 8);
    memcpy(out.data() + 8, "WAVEfmt ", 8);
    put(16, 16);
    put(20, 65537);
    put(24, rate);
    put(28, rate * 2);
    put(32, 16 * 65536 + 2);
    memcpy(out.data() + 36, "data", 4);
    put(40, pcm.size() * 2);
    for (size_t i = 0; i < pcm.size(); i++) {
        int v = lround(pcm[i] * 32767);
        out[44 + 2 * i] = v & 255;
        out[45 + 2 * i] = (v >> 8) & 255;
    }
    return out;
}
// 1280-point mel transform is five interleaved radix-2 transforms.
F spectrum(const F &x, int size, int hop, int bins) {
    int frames = x.size() / hop, groups = size == 1280 ? 5 : 1, n = size / groups;
    F y(bins * frames);
    vector<vector<C>> a(groups, vector<C>(n));
    F win(size);
    for (int j = 0; j < size; j++)
        win[j] = .5 - .5 * cos(2 * pi * j / size);
    for (int f = 0; f < frames; f++) {
        for (int j = 0; j < size; j++) {
            int k = abs(f * hop - (size - hop) / 2 + j);
            if (k >= int(x.size()))
                k = 2 * int(x.size()) - 2 - k;
            a[j % groups][j / groups] = double(x[k]) * win[j];
        }
        for (auto &v : a)
            fft(v);
        for (int k = 0; k < bins; k++) {
            C v = 0;
            for (int g = 0; g < groups; g++)
                v += a[g][k % n] * polar(1., -2 * pi * g * k / size);
            y[k * frames + f] = sqrt(norm(v) + 1e-8);
        }
    }
    return y;
}
F speaker(const F &x, const F &bank) {
    require(bank.size() == 80 * 256, "Bad Kaldi filters");
    F y;
    vector<C> a(512);
    for (size_t i = 0; i + 400 <= x.size(); i += 160) {
        double mean = accumulate(x.begin() + i, x.begin() + i + 400, 0.) / 400;
        for (int j = 0; j < 400; j++)
            a[j] = (x[i + j] - mean - .97 * (x[i + max(0, j - 1)] - mean)) *
                   pow(.5 - .5 * cos(2 * pi * j / 399), .85);
        fill(a.begin() + 400, a.end(), 0);
        fft(a);
        for (int r = 0; r < 80; r++) {
            double sum = 0;
            for (int k = 0; k < 256; k++)
                sum += bank[r * 256 + k] * norm(a[k]);
            y.push_back(log(max(sum, 1. / 8388608)));
        }
    }
    return y;
}
F mel(const F &x, const F &bank) {
    require(bank.size() == 100 * 641, "Bad mel filters");
    auto spec = spectrum(x, 1280, 320, 641);
    int frames = x.size() / 320;
    F y(100 * frames);
    for (int i = 0; i < 100; i++)
        for (int k = 0; k < 641; k++)
            if (float w = bank[i * 641 + k])
                for (int f = 0; f < frames; f++)
                    y[i * frames + f] += w * spec[k * frames + f];
    for (auto &v : y)
        v = (log(max(v, 1e-5f)) + 12) / 7 - 1;
    return y;
}
