// Adapted BF16 GEMM (INT4 packed or direct INT8 weights) from SteerQuant d8705f3. See LICENSE.
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/threadblock/default_epilogue_tensor_op.h"
#include "cutlass/epilogue/threadblock/epilogue_with_visitor_callbacks.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal_with_visitor.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm80.h"
#include "cutlass/gemm/threadblock/mma_pipelined.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"
#include "cutlass/transform/threadblock/regular_tile_iterator_tensor_op.h"

namespace {

using ElementA = int8_t;
using ElementB = int8_t;
using PackedElementB = cutlass::int4b_t;
using ElementAccumulator = int32_t;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;

// FastWAM inference has M=32/129/294. The SM89 path tunes both CTA and warp
// geometry: 64x128 CTAs with 32x64 warps outperform the Cosmos 256x128/64x64
// layout on the measured FastWAM shapes. The old 64x64/64x64 experiment is
// retained separately; reducing only that CTA's size had not improved latency.
template <int TileM, int TileN, int WarpM = 64, int TileK = 128, typename Storage = PackedElementB>
struct SteerTile {
  using ThreadblockShape = cutlass::gemm::GemmShape<TileM, TileN, TileK>;
  using WarpShape = cutlass::gemm::GemmShape<WarpM, 64, TileK>;
  using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;
  using MmaCore = cutlass::gemm::threadblock::DefaultMmaCore<
      ThreadblockShape, WarpShape, InstructionShape, ElementA, LayoutA,
      ElementB, LayoutB, ElementAccumulator, LayoutC,
      cutlass::arch::OpClassTensorOp, 2, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = cutlass::transform::threadblock::PredicatedTileIterator<
      cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
      ElementA, LayoutA, 1, typename MmaCore::IteratorThreadMapA, 16>;
  // A packed INT4 fragment is expanded to INT8 before MMA shared-memory use.
  using IteratorB = cutlass::transform::threadblock::PredicatedTileIterator<
      cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
      Storage, LayoutB, 0, typename MmaCore::IteratorThreadMapB, 16>;
  using SmemIteratorA = cutlass::transform::threadblock::RegularTileIterator<
      cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
      ElementA, typename MmaCore::SmemLayoutA, 0, typename MmaCore::IteratorThreadMapA>;
  using SmemIteratorB = cutlass::transform::threadblock::RegularTileIterator<
      cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
      ElementB, typename MmaCore::SmemLayoutB, 1, typename MmaCore::IteratorThreadMapB>;
  using ThreadblockMma = cutlass::gemm::threadblock::MmaPipelined<
      typename MmaCore::Shape, IteratorA, SmemIteratorA, IteratorB, SmemIteratorB,
      ElementAccumulator, LayoutC, typename MmaCore::MmaPolicy>;
  static int const kPartitionsK = ThreadblockShape::kK / WarpShape::kK;
};

using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

// The visitor epilogue consumes INT32 accumulator fragments inside the GEMM
// kernel, before any global-memory accumulator store. It broadcasts one
// activation scale per row and one weight scale plus bias per output column,
// then stores FP16/BF16 directly. Consequently no [M, N] INT32 tensor is
// materialized in global memory.
template <typename ElementOutput, int TileM = 256, int TileN = 128, int WarpM = 64, int TileK = 128,
          typename Storage = PackedElementB, bool Gated = false>
struct PlainFusedEpilogueGemm {
  using WeightStorage = Storage;
  using ThreadblockShape = typename SteerTile<TileM, TileN, WarpM, TileK, Storage>::ThreadblockShape;
  using WarpShape = typename SteerTile<TileM, TileN, WarpM, TileK, Storage>::WarpShape;
  using ThreadblockMma = typename SteerTile<TileM, TileN, WarpM, TileK, Storage>::ThreadblockMma;
  static int const kPartitionsK = SteerTile<TileM, TileN, WarpM, TileK, Storage>::kPartitionsK;
  static int const kElementsPerAccess = 8;
  static int const kEpilogueStages = 1;

  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
      ThreadblockShape,
      WarpShape,
      ElementOutput,
      kElementsPerAccess,
      kEpilogueStages>;
  using Accumulator = cutlass::epilogue::threadblock::VisitorAccFetch;
  using ActivationScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap,
      float>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies,
      float,
      float,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using ScaleActivation = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply,
      Accumulator,
      ActivationScale>;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap,
      float,
      cute::Stride<cute::_0, cute::_1, cute::_0>>;
  using ScaleWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply,
      ScaleActivation,
      WeightScale>;
  using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap,
      ElementOutput,
      cute::Stride<cute::_0, cute::_1, cute::_0>>;
  using Add = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::plus,
      float,
      float,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using AddBias = cutlass::epilogue::threadblock::Sm80EVT<Add, ScaleWeight, Bias>;
  using Output = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap,
      ElementOutput,
      cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<int64_t, cute::_1, cute::_0>>;
  // Preserve both BF16 rounding points of residual + gate * linear(x).
  // Gate is a strided view of the per-token [M, 6, N] modulation.
  using Aux = cutlass::epilogue::threadblock::VisitorAuxLoad<
      OutputTileThreadMap, ElementOutput, cute::Stride<int64_t, cute::_1, cute::_0>>;
  using RoundedAdd = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::plus, ElementOutput, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using RoundedMul = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementOutput, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Project = cutlass::epilogue::threadblock::Sm80EVT<RoundedAdd, ScaleWeight, Bias>;
  using ApplyGate = cutlass::epilogue::threadblock::Sm80EVT<RoundedMul, Project, Aux>;
  using Residual = cutlass::epilogue::threadblock::Sm80EVT<Add, ApplyGate, Aux>;
  using OutputCallbacks = cutlass::epilogue::threadblock::Sm80EVT<
      Output, std::conditional_t<Gated, Residual, AddBias>>;
  using ThreadMapOutputOp = cutlass::epilogue::thread::LinearCombination<
      ElementOutput,
      kElementsPerAccess,
      ElementAccumulator,
      float>;
  using DefaultEpilogue = typename cutlass::epilogue::threadblock::DefaultEpilogueTensorOp<
      ThreadblockShape,
      typename ThreadblockMma::Operator,
      kPartitionsK,
      ThreadMapOutputOp,
      kElementsPerAccess>::Epilogue;
  using Epilogue = cutlass::epilogue::threadblock::EpilogueWithVisitorCallbacks<
      DefaultEpilogue,
      OutputCallbacks,
      kEpilogueStages>;
  using Kernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      ThreadblockMma,
      Epilogue,
      ThreadblockSwizzle>;
  using DeviceGemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};
void check_cutlass(cutlass::Status status, char const* operation) {
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      operation,
      " failed: ",
      cutlassGetStatusString(status));
}

template <typename Gemm>
void launch_steer_gemm_impl(
    torch::Tensor quantized,
    torch::Tensor packed_weight,
    typename Gemm::OutputCallbacks::Arguments const& output_callbacks,
    cudaStream_t stream) {
  using DeviceGemm = typename Gemm::DeviceGemm;
  int m = static_cast<int>(quantized.size(0));
  int k = static_cast<int>(quantized.size(1));
  int n = static_cast<int>(packed_weight.size(0));
  cutlass::gemm::GemmCoord problem_size(m, n, k);
  typename DeviceGemm::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem_size,
      1,
      output_callbacks,
      quantized.data_ptr<int8_t>(),
      reinterpret_cast<typename Gemm::WeightStorage const*>(packed_weight.data_ptr()),
      nullptr,
      nullptr,
      0,
      0,
      0,
      0,
      k,
      k,
      0,
      0);
  DeviceGemm device_gemm;
  check_cutlass(device_gemm(arguments, nullptr, stream), "CUTLASS SteerQuant launch");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename ElementOutput, int TileM, int TileN, int WarpM = 64, int TileK = 128, typename Storage = PackedElementB>
void launch_steer_gemm(
    torch::Tensor quantized,
    torch::Tensor packed_weight,
    torch::Tensor row_scales,
    torch::Tensor weight_scales,
    std::optional<torch::Tensor> const& bias,
    torch::Tensor output,
    cudaStream_t stream) {
  int64_t n = packed_weight.size(0);
  using Gemm = PlainFusedEpilogueGemm<ElementOutput, TileM, TileN, WarpM, TileK, Storage>;
  typename Gemm::OutputCallbacks::Arguments output_callbacks{
      {
          {
              {
                  {},
                  {row_scales.data_ptr<float>(), 0.0f, {}},
                  {},
              },
              {weight_scales.data_ptr<float>(), 0.0f, {}},
              {},
          },
          {
              bias.has_value()
                  ? reinterpret_cast<ElementOutput const*>(bias->data_ptr())
                  : nullptr,
              ElementOutput(0),
              {},
          },
          {},
      },
      {
          reinterpret_cast<ElementOutput*>(output.data_ptr()),
          {int64_t(n), cute::_1{}, cute::_0{}},
      },
  };
  launch_steer_gemm_impl<Gemm>(quantized, packed_weight, output_callbacks, stream);
}

template <typename Storage>
void launch_steer_gated(
    torch::Tensor q, torch::Tensor w, torch::Tensor rows, torch::Tensor scales,
    std::optional<torch::Tensor> const& bias, torch::Tensor gate,
    torch::Tensor residual, torch::Tensor output, cudaStream_t stream) {
  using BF = cutlass::bfloat16_t;
  using Gemm = PlainFusedEpilogueGemm<BF, 128, 128, 64, 128, Storage, true>;
  auto stride = [](const torch::Tensor& t) {
    return cute::make_stride(int64_t(t.stride(0)), cute::_1{}, cute::_0{});
  };
  typename Gemm::OutputCallbacks::Arguments callbacks{
      {
          {
              {
                  {{{}, {rows.data_ptr<float>(), 0.f, {}}, {}},
                   {scales.data_ptr<float>(), 0.f, {}}, {}},
                  {bias ? reinterpret_cast<BF*>(bias->data_ptr()) : nullptr, BF(0), {}},
                  {},
              },
              {reinterpret_cast<BF*>(gate.data_ptr()), BF(0), stride(gate)},
              {},
          },
          {reinterpret_cast<BF*>(residual.data_ptr()), BF(0), stride(residual)},
          {},
      },
      {reinterpret_cast<BF*>(output.data_ptr()), stride(output)},
  };
  launch_steer_gemm_impl<Gemm>(q, w, callbacks, stream);
}

}  // namespace
