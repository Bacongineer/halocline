// src/models/mistral5/vision.cpp - Pixtral preprocessing (CPU) around the CUDA encoder.
#include "vision.hpp"

#include "halo/core/model_file.hpp"
#include "halo/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace halo::models::mistral5::vision {
namespace {

constexpr double kMean[3] = {0.48145466, 0.4578275, 0.40821073};
constexpr double kStd[3] = {0.26862954, 0.26130258, 0.27577711};
constexpr int kPatch = 14, kMerge = 2, kMaxSide = 1540;

// Area resampling (cv2.INTER_AREA-like): integrate the source over each output pixel's footprint.
void resample_axis(const uint8_t* src, int sw, int sh, int dw, int dh, bool horiz, std::vector<uint8_t>& dst) {
    if (horiz) {
        // src is sh rows x sw; output dw columns
        dst.assign((size_t) dw * (size_t) sh * 3, 0);
        const double scale = (double) sw / (double) dw;
        std::vector<std::pair<int, double>> taps;
        for (int x = 0; x < dw; ++x) {
            const double a = x * scale, b = (x + 1) * scale;
            taps.clear();
            const int i0 = std::max(0, (int) std::floor(a));
            const int i1 = std::min(sw, (int) std::ceil(b));
            double sum = 0.0;
            for (int i = i0; i < i1; ++i) {
                const double lo = std::max(a, (double) i), hi = std::min(b, (double) (i + 1));
                if (hi > lo) { taps.push_back({i, hi - lo}); sum += hi - lo; }
            }
            if (sum <= 0.0) { taps.push_back({std::min(sw - 1, std::max(0, (int) a)), 1.0}); sum = 1.0; }
            for (int y = 0; y < sh; ++y) {
                const uint8_t* row = src + ((size_t) y * sw) * 3;
                uint8_t* out = dst.data() + ((size_t) y * dw + x) * 3;
                for (int ch = 0; ch < 3; ++ch) {
                    double acc = 0.0;
                    for (const auto& t : taps) acc += row[(size_t) t.first * 3 + ch] * t.second;
                    int v = (int) std::lrint(acc / sum);
                    out[ch] = (uint8_t) std::clamp(v, 0, 255);
                }
            }
        }
    } else {
        dst.assign((size_t) sw * (size_t) dh * 3, 0);
        const double scale = (double) sh / (double) dh;
        std::vector<std::pair<int, double>> taps;
        for (int y = 0; y < dh; ++y) {
            const double a = y * scale, b = (y + 1) * scale;
            taps.clear();
            const int i0 = std::max(0, (int) std::floor(a));
            const int i1 = std::min(sh, (int) std::ceil(b));
            double sum = 0.0;
            for (int i = i0; i < i1; ++i) {
                const double lo = std::max(a, (double) i), hi = std::min(b, (double) (i + 1));
                if (hi > lo) { taps.push_back({i, hi - lo}); sum += hi - lo; }
            }
            if (sum <= 0.0) { taps.push_back({std::min(sh - 1, std::max(0, (int) a)), 1.0}); sum = 1.0; }
            for (int x = 0; x < sw * 3; ++x) {
                double acc = 0.0;
                for (const auto& t : taps) acc += src[(size_t) t.first * sw * 3 + x] * t.second;
                const int v = (int) std::lrint(acc / sum);
                dst[(size_t) y * sw * 3 + x] = (uint8_t) std::clamp(v, 0, 255);
            }
        }
    }
}

halo::vision::Image resize_area(const halo::vision::Image& src, int dw, int dh) {
    halo::vision::Image out;
    out.w = dw;
    out.h = dh;
    if (src.w == dw && src.h == dh) {
        out.rgb = src.rgb;
        return out;
    }
    const uint8_t* cur = src.rgb.data();
    int cw = src.w, ch = src.h;
    std::vector<uint8_t> mid, fin;
    if (cw != dw) {
        resample_axis(cur, cw, ch, dw, ch, true, mid);
        cur = mid.data();
        cw = dw;
    }
    if (ch != dh) {
        resample_axis(cur, cw, ch, cw, dh, false, fin);
        cur = fin.data();
        ch = dh;
    }
    out.rgb.assign(cur, cur + (size_t) dw * dh * 3);
    return out;
}

// Normalize to planar [3][h][w] with the CLIP/Mistral constants, then cut raster-order 14x14 patches.
void patchify_raster(const halo::vision::Image& img, std::vector<float>& patches) {
    const int pw = img.w / kPatch, ph = img.h / kPatch;
    const size_t plane = (size_t) img.w * img.h;
    std::vector<float> planar(plane * 3);
    for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c)
            planar[c * plane + i] = (float) ((img.rgb[i * 3 + c] / 255.0 - kMean[c]) / kStd[c]);
    const size_t row = (size_t) 3 * kPatch * kPatch;
    patches.assign((size_t) pw * ph * row, 0.f);
    size_t n = 0;
    for (int py = 0; py < ph; ++py)
        for (int px = 0; px < pw; ++px, ++n) {
            float* d = patches.data() + n * row;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < kPatch; ++ky)
                    std::copy_n(&planar[c * plane + (size_t) ((py * kPatch + ky) * img.w + px * kPatch)], kPatch,
                                d + ((size_t) c * kPatch + ky) * kPatch);
        }
}

}  // namespace

Fit fit_size(int w, int h) {
    if (w <= 0 || h <= 0) return {};
    double fw = w, fh = h;
    const double ratio = std::max(fh / kMaxSide, fw / kMaxSide);
    if (ratio > 1.0) {
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    const int side = kPatch * kMerge;
    const int iw = std::max((int) fw, 1), ih = std::max((int) fh, 1);
    const int nx = (iw - 1) / side + 1;
    const int ny = (ih - 1) / side + 1;
    return {nx, ny, nx * side, ny * side};
}

bool preprocess_image(const uint8_t* data, size_t bytes, Fit& fit, std::vector<float>& patches, std::string& err) {
    halo::vision::Image img;
    if (!halo::vision::decode_image(data, bytes, img, err)) return false;
    fit = fit_size(img.w, img.h);
    if (fit.nx <= 0 || fit.ny <= 0) {
        err = "bad image size";
        return false;
    }
    const halo::vision::Image canvas = resize_area(img, fit.w, fit.h);
    patchify_raster(canvas, patches);
    return true;
}

}  // namespace halo::models::mistral5::vision
