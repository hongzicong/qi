# SpaceDreamer 开发 Orin 算子实测

2026-12-03 在开发板 `haodong-desktop` 上离线回放一份叠杯观测。576 行和 448 行的视频前馈层都适合按方向选实现。升维首选 Qi INT8，降维首选原生 SteerQuant W4A8。FlashRT 的 BF16 注意力可以同时输出供 Sparse-WAM 打分使用的 LSE。对本条全可见观测，原版 PyTorch 注意力省略掩码也能取得接近的整条推理耗时。

## 测量对象

- Jetson AGX Orin 64 GB，16 SM，sm_87，L4T R36.5.0，MAXN，GPU 动态调频。使用现有镜像 `jimmy-spacedreamer:steerquant-w4a8-v1`，CUDA 12.2，NVIDIA Torch 2.4.0a0+07cecf4168.nv24.05。
- 权重 `4f097b0/spacedreamer_20epochs/stack_cups`，SHA-256 `322568d6f49af9d5dec538b20486826a7ac6352b9e1abbcd9870112423cd1570`。与上次 Dense 对齐使用同一份录制 RGB、深度、状态及 seed 0。观测身份及每个层的调用次数见[四步调用清单](inventory.json)。
- 通过 hook 记录四步里的 2,468 次 Linear、480 次注意力，采集每种形状首次出现的实际输入和权重。单算子覆盖 24 种 Dense Linear 形状、4 种额外紧排 Linear 形状和 7 种注意力形状。448 行由真实张量保留首帧 64 个 token、其余八帧各取前 48 个构成。它验证实际矩阵尺寸、布局和计算成本，Sparse-WAM 在线选出的 token 及选择开销还需整条稀疏推理验证。
- 微基准使用 CUDA events。每个实现每轮预热 30 次，计时 200 次，共 3 轮，每轮打乱实现顺序。记录总体中位数、P95 和各轮中位数。权重预打包，含 bias 的完整 Linear 计入运行时量化、矩阵乘和输出处理。W4A8 的 448 行完整调用按 64 和 384 行分开运行，计入两次调用与拼接。[全部形状与原始精度计时](timings.csv)

## 注意力

长视频每步有 30 层，每层与动作共享 K/V，视频 Q 与动作 Q 各调用一次混合注意力，各自另有一次文本交叉注意力。Dense 表中四形状各调用 120 次。以下是单次调用的中位数，单位 µs。

| Q 行 × K/V 行 | 上游 SDPA | SDPA 省略全可见掩码 | FlashRT FA2 + LSE |
|---|---:|---:|---:|
| 576 × 608 | 454 | 219 | 218 |
| 32 × 608 | 202 | 175 | 96 |
| 576 × 128 | 170 | 117 | 92 |
| 32 × 129 | 201 | 116 | 79 |
| 448 × 480 | 302 | 145 | 143 |
| 32 × 480 | 164 | 118 | 115 |
| 448 × 128 | 163 | 115 | 86 |

FA2 用 sm_87 编译，接口为 BF16，batch 1、24 个头、每头 128 维、非因果、标准缩放、无 dropout。所有 7 个形状与独立 FP32 注意力参考比较，输出相对 RMSE 最大 0.00174，FP32 LSE 的最大绝对误差 0.0000134。当前接口适用全可见的注意力，其他掩码须由支持该掩码的实现处理。完整回放先遍历实际调用逐一检查掩码，固定观测下才计时。[逐形状正确性](attention.jsonl)

## 量化和矩阵乘

下表为完整 Linear 的中位数，单位 ms。矩阵从 K 个输入通道变为 N 个输出通道；M 是同时处理的视频 token 数。

| M | K → N | BF16 | Qi INT8 | FlashRT INT8 | 原生 W4A8 |
|---:|---|---:|---:|---:|---:|
| 576 | 3072 → 3072 | 0.416 | 0.309 | 0.380 | 0.333 |
| 448 | 3072 → 3072 | 0.292 | 0.249 | 0.306 | 0.400 |
| 576 | 3072 → 14336 | 2.007 | 0.883 | 1.455 | 1.178 |
| 448 | 3072 → 14336 | 1.299 | 0.710 | 1.148 | 1.509 |
| 576 | 14336 → 3072 | 4.560 | 2.073 | 2.146 | 1.413 |
| 448 | 14336 → 3072 | 1.635 | 1.617 | 1.677 | 1.479 |

- FlashRT 逐行 INT8 量化在六个视频测试形状上为 64–346 µs，未融合的 PyTorch 参考为 442–2376 µs。与 Qi 已有逐行量化相比差距小，例如 576×14336 输入二者均约 345 µs。FlashRT 独立反量化使用两个标量尺度，66–366 µs。逐行激活尺度与逐列权重尺度在 GEMM 尾部应用。[分项对照](auxiliary.jsonl)
- Qi 的 INT8 Linear 可融合 bias。FlashRT 默认 tile 在 6 个形状上返回状态 196615，改用 64×128 tile 后完成。逐形状记录含默认调度失败及回退策略。固定 FlashRT 版本测的是 CUTLASS INT8；另测 PyTorch `_int_mm` 作纯整数乘参照。[完整 Linear 的计时与正确性](linear.jsonl)
- 448 行 FFN 升维时，原生 W4A8 预量化 GEMM 单次约 0.763 ms，分两段约 1.128 ms，完整 Linear 为 1.509 ms。稀疏输入的分组成本会影响选型。原生发布二进制测完整 Linear，裸乘单独编译同一 SteerQuant 源码中的内核入口。[预量化 W4A8 裸乘](raw_w4.jsonl)
- L0 覆盖零行、正负半整数舍入、非默认 CUDA stream、预分配输出及 Graph 回放。逐形状检查包括 INT8 量化整数对独立 CPU 参考逐元素比较、低比特乘积对分块精确 INT32 累加参考比较。W4A8 完整调用使用非恒定分组增益，对照同一量化规则的参考输出。低比特测试尺度用于验证实现；叠杯精度和成功率仍需任务标定与回放。[L0 结果](l0.json)

## 整条离线推理

相同权重、输入与随机种子，两轮独立加载模型，每轮每条路径轮换顺序计时 9 次。测量从输入预处理到返回 32×14 物理动作的墙钟时间，包含两次 VAE 编码和四步去噪。预加载、预热、相机采集和机器人通信在计时区间之外。

| BF16 注意力实现 | 第一轮 P50 | 第二轮 P50 | 合计 18 次 P50 | 合计 P95 |
|---|---:|---:|---:|---:|
| 原版 SDPA | 1.920 s | 1.912 s | 1.916 s | 1.925 s |
| SDPA 省略全可见掩码 | 1.877 s | 1.875 s | 1.876 s | 1.885 s |
| FlashRT FA2 | 1.879 s | 1.875 s | 1.876 s | 1.890 s |

原版固定 seed 重跑动作逐元素相等。与原版比较，无掩码 SDPA、FA2 的最大关节差分别均为 0.01066 rad，最大夹爪差分别为 0.3963 和 0.3988 个原始单位。按每维训练 q01/q99 区间宽度转换到 [-1,1] 尺度，两者动作差的 RMSE 分别为 0.00245 和 0.00242。此试验覆盖一份观测，尚无跨 episode 的轨迹精度或闭环成功率结果。[第一轮逐次计时](policy_three_way_first.json) · [第二轮逐次计时及动作差](policy_three_way.json)

## 四步耗时预算

用实际调用次数乘各形状的计算量。每次 Linear 的乘加计 `2×M×K×N`，注意力两次矩阵乘计 `4×Q×KV×3072`。每步读取一次各 Linear 权重，允许跨步保留 16 MiB；激活搬运、量化尺度、VAE、归一化、RoPE、softmax、稀疏选择与调度的额外成本没有计入理论模型。对既定执行方式，取计算时间与搬运时间的较大值。数字单位为秒。

| 四步配置 | 理想硬件峰值下限 | 按本板实测峰值的乐观估算 | 逐形状 Linear 与注意力中位数之和 |
|---|---:|---:|---:|
| 四步 Dense BF16，原版注意力 | 0.506 | 0.703 | 1.367 |
| 四步 Dense BF16，FA2 | 0.506 | 0.703 | 1.302 |
| 四步 Dense，视频 FFN 升维 W8、降维 W4，其余 BF16，FA2 | 0.362 | 0.514 | 0.789 |
| 四步 Dense，支持的 Linear 均 W8，FA2 | 0.261 | 0.355 | 0.743 |
| 一步 Dense + 三步 K48，视频 FFN 升维 W8、降维 W4，其余 BF16，FA2 | 0.304 | 0.431 | 0.707 |
| 一步 Dense + 三步 K48，支持的 Linear 均 W8，FA2 | 0.217 | 0.296 | 0.649 |

理想模型假设 GPU 稠密 BF16 42.5 TFLOP/s、INT8 85 TOP/s、带宽 204.8 GB/s。原生 W4 解包后按 INT8 做乘法。实测峰值估算用本板测得的各形状最高吞吐，BF16 为 30.59 TFLOP/s，W8 为 62.47 TOP/s，W4 为 54.46 TOP/s，256 MiB 复制的读写带宽为 167.45 GB/s。逐算子相加假设顺序执行，受缓存、频率及调用开销影响。此表中的低比特及稀疏组合均为成本估算。[机器可读预算](budget.json) · [设备与带宽测量](bandwidth.json) · [NVIDIA Orin 技术手册，第 4–6 页](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf)

## 复现与算子接口

从 Qi 根目录运行。设置 `CUTLASS_PATH` 为已检出 `da5e086dab31d63815acafdac9a9c5893b1c69e2` 的 CUTLASS 仓库，`FLASHRT_SOURCE` 为提交 `33be2af632383e38bd93825a0a82f1a20096238b` 的 FlashRT 仓库，`OUTPUT_DIR` 为本轮独立输出目录。基准按已写入的形状断点续跑。录制观测、模型和原生扩展的位置可分别通过 `OBSERVATION`、`ASSETS_DIR`、`W4_CACHE` 指定。FA2 使用该 FlashRT 版本自带的 CUTLASS 头文件。[FlashRT 固定源码](https://github.com/flashrt-project/FlashRT/tree/33be2af632383e38bd93825a0a82f1a20096238b)

```bash
bench=scripts/orin_kernels
for job in build build_ops capture l0; do
    "$bench/run-container.sh" "$bench/$job.py" || exit 1
done
for group in attention linear; do
    "$bench/run-container.sh" "$bench/measure.py" "$group" || exit 1
done
for job in auxiliary build_w4 w4_measure full_policy; do
    "$bench/run-container.sh" "$bench/$job.py" || exit 1
done
python3 "$bench/report.py" "$OUTPUT_DIR"
```

I1 实验接口注册在 `torch.ops.qi_orin`。调用方预分配输出，算子在当前 stream 启动。FA2 的输入为连续的 BF16 `[1,S,24,128]`，返回同布局输出和 FP32 `[1,24,Q]` LSE。量化接受 BF16 `[M,K]`，输出 INT8 同形张量及 M 个 FP32 尺度。GEMM 接受 INT8 激活和 `[N,K]` 权重、M 个激活尺度、N 个权重尺度，输出 BF16 `[M,N]`。独立反量化接受 INT32 输入及两个标量尺度。接口、容量和数值测试位于[构建与测试目录](../../../scripts/orin_kernels)。上表测量使用隔离基准扩展。随后发布的 Qi wheel 将 FA2、量化和反量化注册为 `torch.ops.qi_flashrt`，矩阵乘复用既有 `qi_int8_w8a8`。安装包在第二个容器中通过 4 项测试。[安装与调用](../../../README.md#在-jetson-orin-安装已验证的算子) · [验收日志](wheel-install.txt)
