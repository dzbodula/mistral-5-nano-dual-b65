// Image preprocessing for the vision tower, matching mistral-common's ImageEncoder:
// RGB (transparent -> white), token grid = ceil(size / (patch * merge)) after scaling the
// longer side down to max_image_size, cv2.resize INTER_CUBIC (float32) to grid * 28 pixels,
// CLIP mean/std normalization, CHW float32.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nemo::vision {

struct ImageInput {
    int w_tok = 0, h_tok = 0;   // merged-token grid (each token = 2x2 patches of 14 px)
    int width = 0, height = 0;  // resized pixel size (w_tok * 28, h_tok * 28)
    std::vector<float> chw;     // [3][height][width], normalized
};

// RGB8 interleaved pixels -> model input.
ImageInput preprocess_rgb8(const uint8_t* rgb, int w, int h, int max_image_size = 1540, int patch = 14, int merge = 2);
// Loads PNG/JPEG/BMP/... (stb_image) and preprocesses it. Throws on failure.
ImageInput load_image(const std::string& path, int max_image_size = 1540, int patch = 14, int merge = 2);
// Same from encoded bytes in memory (e.g. a base64 data URL).
ImageInput load_image_memory(const uint8_t* data, size_t size, int max_image_size = 1540, int patch = 14, int merge = 2);

// cv2.resize(INTER_CUBIC) for float32 single-channel planes (A = -0.75, half-pixel centers,
// replicated border). Exposed for tests.
void resize_cubic_cv(const float* src, int sw, int sh, float* dst, int dw, int dh);

}  // namespace nemo::vision
