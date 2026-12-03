# SpaceDreamer 叠杯 Dense BF16 离线基线

该 profile 在 Orin sm87 上读取外部头部 RGB、同帧米制 VDA 深度和 14 维物理状态，输出 20 Hz 的 32×14 绝对关节与夹爪位置。模型为 `qshou-coder/SpaceDreamer_Galexea` 的 `4f097b0fed816316fdaa62b3dbdb4d6c73d427ef`，使用 `spacedreamer_20epochs/stack_cups`、固定文本条件、四步 eager 推理。

## 复现

在 Qi 目录的同级目录放置 `spacedreamer-assets/4f097b0/spacedreamer_20epochs/`。目录须包含原始 `release_manifest.json`、`runtime/`、`stack_cups/` 和 `assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth`。准备时按清单校验所有文件。配置中的 checkpoint 路径相对配置文件解析，也可在独立配置中指向同版本资产。固定提示词使用任务的 `text_context.pt`，录制深度直接作为输入。

在已有 SpaceDreamer NVIDIA Torch 2.4 环境内，从 Qi 仓库根目录执行。将 `OBS` 设为实际录制 NPZ（包含 `head_rgb`、`depth_m`、`state`），将 `OUT` 设为新结果目录。

```bash
export PYTHONPATH="$PWD/src"
python scripts/compare_spacedreamer_dense.py reference --observation "$OBS" --seed 0 --output "$OUT/ref.npz"
python scripts/compare_spacedreamer_dense.py reference --observation "$OBS" --seed 0 --output "$OUT/ref-repeat.npz"
python scripts/compare_spacedreamer_dense.py qi --observation "$OBS" --seed 0 --output "$OUT/qi.npz"
python scripts/compare_spacedreamer_dense.py compare "$OUT/ref.npz" "$OUT/ref-repeat.npz" --report "$OUT/repeat.json"
python scripts/compare_spacedreamer_dense.py compare "$OUT/ref.npz" "$OUT/qi.npz" --report "$OUT/alignment.json"
```

两条路径各在独立进程 load、预热一次，再在相同输入和 seed 下采集。原版通过发布的 `SpaceDreamerGalaxea.infer_action` 采集。临时观察点仅记录采样函数的实际随机输出、模型每步的前向结果及下一步输入。Qi 通过 `EngineConfig.load → prepare → session.infer` 运行，由 `models/spacedreamer/dense.py` 组织预处理、采样和解码，复用固定版本权重加载器、模型层和 scheduler。

33 个采集点覆盖 5 个条件张量、2 份原始噪声、每步两个 timestep、两份速度和两份更新后 latent，以及归一化和物理动作。视频更新后取 RGB/depth 条件帧已回填的值，最后一步从上游返回的 RGB、depth、point 拼回完整视频张量。比较器检查证据完整性、条件身份、shape、原始 dtype 和有限性，在 JSON 中报告每个张量的最大绝对误差、RMSE 及第一个分歧。逐元素相等时退出码为 0。BF16 扩展为 float32 存入 NPZ，原 dtype 单独记录。正常 Qi 请求省略 `alignment_trace`，逐步拷回 CPU 只用于离线诊断。

## 开发 Jetson 实测（2026-12-03）

使用 Orin sm87、NVIDIA Torch `2.4.0a0+07cecf4168.nv24.05`、CUDA 12.2。检查点 SHA-256 为 `322568d6f49af9d5dec538b20486826a7ac6352b9e1abbcd9870112423cd1570`。输入取录制 episode `R2026B63T0A9900010_20260824184748417_RAW/fraction-50.npz`，SHA-256 为 `21b0697ead771920603a0044b201d8a18b5c4ab4167fad79cff80c325cb13daa`。

| 对照（seed 0） | 逐元素相等检查点 | 全部检查点最大绝对误差 | 最终 32×14 动作 RMSE |
|---|---:|---:|---:|
| 原版两次独立加载 | 33/33 | 0 | 0 |
| 原版与 Qi session | 33/33 | 0 | 0 |

两路视频与动作 timestep 分别为 [1000,936,832,624] 和 [1000,752,500,250]。三份 NPZ 和逐项报告保存在开发工作区 `SpaceDreamer_qi_runs/cup20-dense-seed0/`。该结果覆盖一份录制观测、一个 seed，验证范围为离线预测。

## 算子对照

当前叠杯 profile 使用 Dense BF16 eager。Qi 在四个去噪步调用固定版本的 `policy.model`。上游函数虽叫 `flash_attention`，内部实际调用 PyTorch 的 `scaled_dot_product_attention`（SDPA）。Qi wheel 提供的 FlashRT 内核由调用方显式加载。下表的“可直接用”表示接口能满足所列条件，“待测”表示尚无该替换在此模型上的 Orin 验证。[默认配置](../configs/engine/spacedreamer_stack_cups_orin_bf16.json) · [四步调用入口](../src/qi/models/spacedreamer/dense.py)

### 每个 Transformer block

两个专家各有 30 层，视频隐藏维 3072，动作隐藏维 576。执行顺序来自 `controlled_directional_mot.py`、`wan22/mot.py` 和 `wan22/wan_video_dit.py`。表中耗时为开发 Orin 实测中位数。线性层计入激活量化、矩阵乘和输出处理，权重已预打包。448 行由原始张量按帧抽取，用于测紧排后形状。[FlashRT 固定源码](https://github.com/flashrt-project/FlashRT/tree/33be2af632383e38bd93825a0a82f1a20096238b/csrc) · [逐尺寸计时](validation/2026-12-03-orin-kernels/timings.csv)

| Block 中的运算 | FlashRT 对应内核及适配条件 | Orin 选型 |
|---|---|---|
| 时间调制，学习到的参数加 timestep 调制量，再拆六份 shift、scale、gate | `wan_adaln_residual_ln_bf16` 可作融合模板。需适配逐 token 与广播两种形状、参数顺序和 dtype | 保留上游加法和视图。融合整段的收益待测 |
| 自注意力前 norm1、FFN 前 norm2，再做 `x × (1 + scale) + shift` | 两处均为无 affine 的 LayerNorm。`wan_adaln_residual_ln_bf16` 需适配残差输入、舍入位置；`gate_residual_ada_norm_int8` 使用 AdaRMS 和动态尺度 | BF16 沿用上游。若融合 SteerQuant 静态尺度，需开发对应的 LayerNorm/量化路径 |
| 自注意力及交叉注意力各自的 Q/K/V/O Linear | `cutlass_sm80_int8_rowwise*.cu` 可用于 W8A8 实验，需逐层量化权重、计入 bias 与尺度。两专家各有独立投影 | 基线为 BF16。视频 576 行、3072→3072 为 Qi INT8 0.309 ms、FlashRT INT8 0.380 ms。动作、文本投影按各自尺寸取数 |
| 自注意力和交叉注意力的 Q/K RMSNorm | `rms_norm_hf_bf16` 可直接对照。此处沿投影后的 3072 维做 FP32 统计，转回原 dtype 再乘权重，需核对 eps 和 Torch 2.4 归约顺序 | 保留上游，单算子对齐和耗时待测 |
| 自注意力的 Q/K RoPE | `rope_apply`、`qkv_split_rope` 需适配。上游按相邻通道组成复数，视频用 3D、动作用 1D 位置。投影与 RMSNorm 在旋转前完成 | 保留上游。稀疏紧排后须使用原位置索引 |
| 视频与动作 K/V 拼接、按 Q 取 mask | 上游用 `cat` 和切片。FA2 接受已经排好的 K/V，当前 Qi 封装只支持全可见非因果输入 | 保留两次按专家发起的调用。需要掩码时使用支持原掩码的 SDPA |
| 混合自注意力，视频 Q 和动作 Q 各读两流的 K/V | 全可见时可直接用 `fvk_attention_fa2_fwd_bf16`，同时输出 FP32 LSE。Q×KV 为 576×608、32×608，K48 对应 448×480、32×480 | Dense 保留 SDPA。576×608 上 FA2 为 218 µs，全可见无掩码 SDPA 为 219 µs；32×608 上分别为 96、175 µs。稀疏打分若消费 LSE，另测完整稀疏路径 |
| 自注意力输出、FFN 输出各做一次门控残差 `x + gate × y` | `gate_mul_residual`、`wan_gated_residual_bf16` 需对照 gate 广播、原地写入及乘加舍入 | 保留原版。单独替换和跨相邻算子融合均待测 |
| 交叉注意力前 norm3，交叉输出加回残差 | norm3 带 affine。`bias_residual_layer_norm_bf16` 是先合并输入再归一化，需核对 bias、残差归属与执行顺序；普通加法可对照 `residual_add` | 保留上游 norm3 和跨分支加法 |
| 文本交叉注意力 | 全可见时可直接用同一 FA2，视频 Q×KV 为 576×128（K48 为 448×128），动作为 32×129；带屏蔽位置时使用原 mask | Dense 保留 SDPA；两处不同的文本长度和 mask 分别验证 |
| FFN 升维、降维，视频 3072→14336→3072，动作 576→2304→576 | FlashRT W8A8 GEMM 可作对照。Qi INT8 与原生 SteerQuant W4A8 都已有实现 | 视频优先试升维 Qi INT8、降维 W4A8。576 行分别为 0.883、1.413 ms；448 行为 0.710、1.479 ms。动作侧 32 行两处均是 Qi INT8 在本次完整 Linear 对照中最短，量化整条动作路径的精度另验 |
| FFN 中间的 tanh-GELU | `bias_gelu_bf16_strict` 对应该近似形式。融合需改造 Linear 的 bias 边界，避免 bias 加两次，并核对转 BF16 的位置 | 保留上游 GELU，融合后的完整 FFN 待测 |

### 量化、稀疏和 block 外部

| 运算 | 对照与决定 |
|---|---|
| 动态 INT8 激活量化和反量化 | FlashRT `quantize_int8_rowwise` 可直接用；576×14336 上与 Qi 的逐行量化均约 345 µs。`dequant_int32_to_bf16` 只接受两个标量尺度。需要逐行激活和逐列权重尺度时走 GEMM 尾部 |
| SteerQuant 与 Sparse-WAM 专用逻辑 | 分组尺度与 packed W4 乘法复用已有 SteerQuant 内核。按原位置 gather、scatter 和被删 token 的速度合并沿用 Sparse-WAM 逻辑；若要把这些步骤融合为一个 kernel，需专项开发和验证 |
| 观测、VAE、patch、条件嵌入 | 保留训练预处理和 RGB/depth 两次 VAE encode。联合 latent 为 [1,144,9,16,16]，patch 后为 576 个视频 token，另有 32 个动作 token。保留帧 0 的 point timestep adapter、状态及文本顺序 |
| 预测头、两套 scheduler、动作解码 | 沿用原版视频/动作预测头与各自的 delta，保留 RGB/depth 条件回填。FlashRT `gpu_euler_step` 的 FP32 动作缓存、FP16 速度接口需适配；随后仍按训练统计反归一化为 32×14 物理动作 |

**选择默认实现的依据。** 同一叠杯观测、seed 0，每条路径各跑 18 次。四步 P50 为原版 SDPA 1.916 s、全可见无掩码 SDPA 1.876 s、FA2 1.876 s。后两项的最终动作均与原版有差异。现有结果支持保留 Dense BF16 对齐基线；新配置应比较完整四步耗时和多条录制轨迹的动作误差，再决定是否启用。Sparse-WAM 消费 LSE 的收益、混合 W8/W4 的端到端收益均待实测。[实测报告](validation/2026-12-03-orin-kernels/README.md)

## I2 与 I4 草案

I2 拟按 denoise step、专家、block 下标及 Linear site 标记校准输入。稠密混合自注意力沿发布包中 MoT 的 video、action 顺序拼接，对应区间为 [0,576)、[576,608)。后续校准格式需记录 checkpoint、site、步号、token 分组与尺度，Graph 路径需提供 device 步号。当前采集器用于离线采样对齐。

I4 拟由现有 5570 服务按 profile 创建并预热 Qi 引擎，接收同帧 RGB/depth/state bundle，映射成一次 action 请求，返回物理动作。health 报告实际 revision、任务、步数和后端；响应分阶段计时覆盖预处理、两次 VAE、去噪和动作解码。服务及现场调度在第 2 周单独验证。
