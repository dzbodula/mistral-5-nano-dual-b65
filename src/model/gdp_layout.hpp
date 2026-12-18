// GDP mixer (Gated DeltaProduct) dimensions and the fused-projection layout.
//
// The engine concatenates the six GDP input projections of a layer into one
// [18528 x 3072] matrix so a single GEMV produces, in this order:
//   q[3072] (h,d) | k[9216] (h,j,d) | v[4608] (h,j,dv) | beta[72] (h,j) | decay[24] (h) | gate[1536] (h,dv)
// Channel orders are the checkpoint's (head-major, then householder step).
#pragma once

namespace nemo::gdp {

constexpr int kHeads = 24;
constexpr int kDk = 128;
constexpr int kDv = 64;
constexpr int kSteps = 3;      // Householder steps per token
constexpr int kConv = 4;       // causal conv kernel size
constexpr float kQScale = 0.08838834764831845f;  // 128^-0.5
constexpr float kL2Eps = 1e-6f;
constexpr float kNormEps = 1e-5f;  // gated RMSNorm eps (params.json norm_eps)

constexpr int kQ = kHeads * kDk;               // 3072
constexpr int kK = kHeads * kSteps * kDk;      // 9216
constexpr int kV = kHeads * kSteps * kDv;      // 4608
constexpr int kBeta = kHeads * kSteps;         // 72
constexpr int kDecay = kHeads;                 // 24
constexpr int kGate = kHeads * kDv;            // 1536
constexpr int kConvChannels = kQ + kK + kV;    // 16896

constexpr int kOffQ = 0;
constexpr int kOffK = kOffQ + kQ;
constexpr int kOffV = kOffK + kK;
constexpr int kOffBeta = kOffV + kV;
constexpr int kOffDecay = kOffBeta + kBeta;
constexpr int kOffGate = kOffDecay + kDecay;
constexpr int kProjRows = kOffGate + kGate;    // 18528

constexpr int kStateFloats = kHeads * kDv * kDk;              // 196608 per layer
constexpr int kConvStateFloats = kConvChannels * (kConv - 1);  // 50688 per layer

// Fused-projection layout for NH heads (24; 12 per GPU under tensor parallel): same order,
// each GPU's rows are its own heads' rows.
template <int NH>
struct Layout {
    static constexpr int kQ = NH * kDk, kK = NH * kSteps * kDk, kV = NH * kSteps * kDv, kBeta = NH * kSteps, kDecay = NH,
                         kGate = NH * kDv;
    static constexpr int kOffQ = 0, kOffK = kQ, kOffV = kOffK + kK, kOffBeta = kOffV + kV, kOffDecay = kOffBeta + kBeta,
                         kOffGate = kOffDecay + kDecay, kProjRows = kOffGate + kGate;
    static constexpr int kConvChannels = kQ + kK + kV;
    static constexpr int kStateFloats = NH * kDv * kDk, kConvStateFloats = kConvChannels * (kConv - 1);
};

// Per-layer small parameters (FP32 on device).
struct SmallParams {
    const float* conv_w;   // [16896][4]  channel order = q | k | v (same as projection)
    const float* a_log;    // [24]
    const float* dt_bias;  // [24]
    const float* o_norm;   // [1536]
};

}  // namespace nemo::gdp
