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

以下形状来自固定的 `training_config.json` 和实际模型构建路径。batch 为 1，两个专家各 30 层。算子文件名相对于发布包的 `runtime/source/`。候选算子用于安排后续移植；本基线使用发布实现。

| 阶段与上游位置 | Dense 路径和输入 | FlashRT 候选、适配条件 |
|---|---|---|
| 预处理与 VAE，`spacedreamer_galexea.observation_pixels`、`train_joint_rgb_depth.load_vae` | RGB letterbox、米制深度裁剪与缩放，两次共享 VAE encode，各得 [1,48,1,16,16]；q01/q99 state [1,14] | 保留训练预处理和 VAE，独立比较编码结果 |
| Patch、状态与文本，`wan_rgb_action_mot.RgbActionMoT.forward`、`wan_rgb_depth_point_initialization` | 联合潜变量 [1,144,9,16,16] 分成 576 个视频 token；动作 32 个。状态并入动作专家的文本条件，文本长度分别为 128、129 | 保留帧 0 的 point timestep adapter、位置索引和状态 token 顺序 |
| LayerNorm、modulate，`wan22/mot.MoT._build_expert_attention_io`、`_apply_expert_post_block` | 视频宽 3072，动作宽 576；norm1、norm2 无 affine，norm3 有 affine；调制为 x × (1 + scale) + shift | 第 2 周评估 residual + LN 变体。联合调制和静态量化需要适配 AdaLN |
| QKV / O 投影，`wan22/wan_video_dit.SelfAttention`、`MoT` | 两个专家独立 Linear，Q/K/V 投到 24×128 通道，按序拼接两流 | BF16 Linear 为基准；INT8 tile、行量化只作候选，SteerQuant 另需静态尺度 |
| Q/K RMSNorm 和 RoPE，`wan22/wan_video_dit.RMSNorm`、`rope_apply` | RMS 统计用 FP32。视频按 3D、动作按 1D 位置旋转，保留复数布局和原有计算精度 | 第 2 周核对 rope_apply 布局，第 5 周再验证 RMSNorm + RoPE 融合 |
| 混合自注意力，`MoT._mixed_attention`；文本交叉注意力，`CrossAttention` | 共享 K/V 长 608，视频 Q 长 576、动作 Q 长 32，分两次调用，head dim 128。交叉注意力的 Q×KV 分别为 576×128 与 32×129。四种形状在四步推理中各调用 120 次 | FA2 BF16 + LSE 候选；分别测混合和短 Q 形状，核对 mask、scale、LSE 和输出误差 |
| 残差与 FFN，`MoT._apply_expert_post_block`、`wan_video_dit.DiTBlock` | gate × 输出 + residual；FFN 分别为 3072→14336→3072 和 576→2304→576；tanh 近似 GELU | 评估 bias_gelu_bf16_strict 前核对近似方式；gate/residual 与 AdaLN 静态量化融合需改造 |
| 预测头、两个 scheduler，`RgbActionMoT.forward`、`WanContinuousFlowMatchScheduler` | 输出联合视频速度和动作速度；两路 shift 为 5 和 1，各用自己的 delta 更新，随后回填 RGB/depth 第 0 帧；point 仍采样 | 比对 gpu_euler_step 的精度和运算顺序；保持两套时间表 |
| 动作解码，`spacedreamer_galexea.denormalize` | action[0] → FP32 → clip 和反归一化 → [32,14]。顺序为左臂 6、左夹爪、右臂 6、右夹爪 | 沿用同任务训练统计和物理单位 |

开发 Orin 上的 FlashRT、Qi INT8 与原生 W4A8 计时和正确性结果见[算子实测报告](validation/2026-12-03-orin-kernels/README.md)。

## I2 与 I4 草案

I2 拟按 denoise step、专家、block 下标及 Linear site 标记校准输入。稠密混合自注意力沿发布包中 MoT 的 video、action 顺序拼接，对应区间为 [0,576)、[576,608)。后续校准格式需记录 checkpoint、site、步号、token 分组与尺度，Graph 路径需提供 device 步号。当前采集器用于离线采样对齐。

I4 拟由现有 5570 服务按 profile 创建并预热 Qi 引擎，接收同帧 RGB/depth/state bundle，映射成一次 action 请求，返回物理动作。health 报告实际 revision、任务、步数和后端；响应分阶段计时覆盖预处理、两次 VAE、去噪和动作解码。服务及现场调度在第 2 周单独验证。
