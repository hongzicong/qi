# Orin forward kernels

The source is from [FlashRT at 33be2af](https://github.com/flashrt-project/FlashRT/tree/33be2af632383e38bd93825a0a82f1a20096238b). The attention wrapper, the two BF16 head-dimension-128 translation units and their header dependencies are copied verbatim. The quantization translation unit contains the upstream dynamic rowwise INT8 and scalar INT32-to-BF16 routines with a reduced include list. The reference for the header subset is nvcc 12.2 dependency output for SM87.

FlashRT includes its Apache-2.0 LICENSE and NOTICE here. The FlashAttention and CUTLASS subdirectories include their respective BSD licenses. The embedded attention CUTLASS headers belong to the FlashAttention snapshot. Qi's INT8 GEMM uses its existing, separately pinned CUTLASS submodule. See the upstream [vendor record](csrc/attention/flash_attn_2_src/VENDOR.md).
