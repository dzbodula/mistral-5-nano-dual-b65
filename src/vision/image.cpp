#include "vision/image.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "../../third_party/stb_image.h"

namespace nemo::vision {

namespace {
void cubic_coeffs(float x, float c[4]) {
    constexpr float A = -0.75f;
    c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    c[3] = 1.f - c[0] - c[1] - c[2];
}
struct Tab {
    std::vector<int> ofs;     // [dn][4] clamped source indices
    std::vector<float> coef;  // [dn][4]
};
Tab make_tab(int sn, int dn) {
    Tab t;
    t.ofs.resize(size_t(dn) * 4);
    t.coef.resize(size_t(dn) * 4);
    const double scale = double(sn) / dn;
    for (int i = 0; i < dn; ++i) {
        const float fx = float((i + 0.5) * scale - 0.5);
        const int sx = int(std::floor(fx));
        float c[4];
        cubic_coeffs(fx - float(sx), c);
        for (int k = 0; k < 4; ++k) {
            t.ofs[size_t(i) * 4 + k] = std::clamp(sx - 1 + k, 0, sn - 1);
            t.coef[size_t(i) * 4 + k] = c[k];
        }
    }
    return t;
}
}  // namespace

void resize_cubic_cv(const float* src, int sw, int sh, float* dst, int dw, int dh) {
    const Tab tx = make_tab(sw, dw), ty = make_tab(sh, dh);
    std::vector<float> tmp(size_t(sh) * dw);  // horizontal pass first (as OpenCV)
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < dw; ++x) {
            const float* r = src + size_t(y) * sw;
            const int* o = &tx.ofs[size_t(x) * 4];
            const float* c = &tx.coef[size_t(x) * 4];
            tmp[size_t(y) * dw + x] = r[o[0]] * c[0] + r[o[1]] * c[1] + r[o[2]] * c[2] + r[o[3]] * c[3];
        }
    for (int y = 0; y < dh; ++y) {
        const int* o = &ty.ofs[size_t(y) * 4];
        const float* c = &ty.coef[size_t(y) * 4];
        for (int x = 0; x < dw; ++x)
            dst[size_t(y) * dw + x] = tmp[size_t(o[0]) * dw + x] * c[0] + tmp[size_t(o[1]) * dw + x] * c[1] +
                                      tmp[size_t(o[2]) * dw + x] * c[2] + tmp[size_t(o[3]) * dw + x] * c[3];
    }
}

ImageInput preprocess_rgb8(const uint8_t* rgb, int w, int h, int max_image_size, int patch, int merge) {
    double ws = w, hs = h;
    const double ratio = std::max(hs / max_image_size, ws / max_image_size);
    if (ratio > 1) {  // Python round(): half to even
        ws = std::max(std::nearbyint(ws / ratio), 1.0);
        hs = std::max(std::nearbyint(hs / ratio), 1.0);
    }
    const int tok = patch * merge;
    ImageInput out;
    out.w_tok = (int(ws) - 1) / tok + 1;
    out.h_tok = (int(hs) - 1) / tok + 1;
    out.width = out.w_tok * tok;
    out.height = out.h_tok * tok;
    static constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    out.chw.resize(size_t(3) * out.height * out.width);
    std::vector<float> plane(size_t(w) * h);
    for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < plane.size(); ++i) plane[i] = float(rgb[i * 3 + size_t(c)]);
        float* dst = out.chw.data() + size_t(c) * out.height * out.width;
        resize_cubic_cv(plane.data(), w, h, dst, out.width, out.height);
        for (size_t i = 0; i < size_t(out.height) * out.width; ++i) dst[i] = (dst[i] / 255.f - kMean[c]) / kStd[c];
    }
    return out;
}

namespace {
ImageInput from_rgba(uint8_t* px, int w, int h, int max_image_size, int patch, int merge) {
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i) {  // composite over white (PIL paste with alpha mask)
        const int a = px[i * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            const int v = px[i * 4 + size_t(c)];
            rgb[i * 3 + size_t(c)] = uint8_t(a == 255 ? v : (v * a + 255 * (255 - a) + 127) / 255);
        }
    }
    stbi_image_free(px);
    return preprocess_rgb8(rgb.data(), w, h, max_image_size, patch, merge);
}
}  // namespace

ImageInput load_image(const std::string& path, int max_image_size, int patch, int merge) {
    int w = 0, h = 0, n = 0;
    uint8_t* px = stbi_load(path.c_str(), &w, &h, &n, 4);  // RGBA
    if (!px) throw std::runtime_error("cannot load image " + path + ": " + stbi_failure_reason());
    return from_rgba(px, w, h, max_image_size, patch, merge);
}

ImageInput load_image_memory(const uint8_t* data, size_t size, int max_image_size, int patch, int merge) {
    int w = 0, h = 0, n = 0;
    uint8_t* px = stbi_load_from_memory(data, int(size), &w, &h, &n, 4);
    if (!px) throw std::runtime_error(std::string("cannot decode image: ") + stbi_failure_reason());
    return from_rgba(px, w, h, max_image_size, patch, merge);
}

}  // namespace nemo::vision
