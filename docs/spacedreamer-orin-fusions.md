# SpaceDreamer 第四周 · Orin 离线复现与集成说明

适用开发板为 Jetson Orin SM87。基于 Qi `357f2b4`，模型固定为 `4f097b0fed816316fdaa62b3dbdb4d6c73d427ef` 发布的 `spacedreamer_20epochs`。四步采样、SDPA 注意力、batch 1、20 Hz、输出 32 行 × 14 通道。当前只做叠杯子、拉拉链、插充电器。原始发布清单的哈希保持不变，所以不要删改原清单里的网球条目。

[查看三任务验证报告](validation/2026-12-24-spacedreamer-orin/README.md)。下方的安装步骤适用于本地交接包。使用 Git 源码时，请按文末说明构建 wheel，再用脚本生成配置。

## 先确认环境

开发板实测环境为 Linux aarch64、CPython 3.10、NVIDIA PyTorch `2.4.0a0+07cecf4168.nv24.05`、CUDA 12.2，镜像为 `jimmy-spacedreamer:steerquant-w4a8-v1`。安装包带 `_orin_ops`、`_steer_ops`，没有构建与本次推理无关的通用 `_int8_w8a8_ops`。仍需原有 SpaceDreamer 环境、SteerQuant 的 `fastwam_steerquant` 和基座文件。回放还需要原部署的 `spacedreamer_r1` 数据契约、MCAP 读取依赖、OpenCV、VDA 源码及米制 ViT-B 权重。

交接包只带代码、配置、测试和结果。模型、量化权重、深度估计权重和机器人录像均沿用本地文件。当前配置使用此前 32 个观测校准的 60 个视频 FFN 线性层。拉拉链使用 W8A8，另两项使用 W4A8。充电器选择 20 轮的基座，现场 `charger_1114` 的权重需单独评估。

在解压后的交接包根目录运行。用独立目录加载安装包，原 Python 环境中的 Qi 保持原样。已有的 SteerQuant 和数据依赖应能从同一 Python 环境导入。

```bash
sha256sum -c SHA256SUMS
python -m pip install --no-index --no-deps --target ./local-qi wheels/qi-*.whl
export PYTHONPATH="$PWD/local-qi:$PWD/scripts:${PYTHONPATH:-}"
python -c "import qi,torch; print(qi.__file__,torch.__version__,torch.version.cuda,torch.cuda.get_device_capability())"
python tests/test_spacedreamer_profiles.py
python tests/test_spacedreamer_fusions.py
```

包内 `profiles/` 的路径按配置文件所在目录解析。可将 `release/` 指向 `spacedreamer_20epochs/`、`calibration/` 指向本轮权重的父目录。也可把下方变量改为环境中对应的实际路径，直接生成新配置。每个任务生成 `bf16`、`previous`、`fused` 三份，输出目录不要包含同名文件。

```bash
RELEASE="$PWD/release"
CAL="$PWD/calibration"
for task in stack_cups zipper_pulling plug_in_charger; do
    bits=4
    if [ "$task" = zipper_pulling ]; then bits=8; fi
    python scripts/make_spacedreamer_orin_profiles.py \
        --task "$task" --release "$RELEASE" --bits "$bits" \
        --calibration "$CAL/$task/w${bits}a8/checkpoint.pt" --out new-profiles
done
```

## 在开发板复现

- 基座目录需有原始 `release_manifest.json`、`runtime/`、VAE 资产和相应任务目录中的权重与元数据。配置里的 `checkpoint` 指向 `<任务>/final_weights.pt`。
- 在本项目根目录下，基座位于 `spacedreamer-assets/4f097b0/spacedreamer_20epochs/`，校准结果位于 `SpaceDreamer_qi_runs/week3-ffn32-20261219T185923-v7Ds/calibration/`。校准文件摘要见交接包 `results/offline.csv`。
- 用实际路径设置 `FFN` 为上述 `week3-ffn32-20261219T185923-v7Ds`，`W2` 为 `SpaceDreamer_qi_runs/week2-data`。下面保留两个观测目录的顺序。前者每任务 9 个测试输入，后者 3 个，合计来自 3 段独立测试录像。默认使用 5 个种子。
- 只取首个输入验证 33 个中间结果与普通执行的一致性，再用种子 0 对照同输入时延。去噪以外的观测处理和动作解码包含在计时内。录像解码、模型加载、Graph 捕获、检查点拷贝和 VDA 另计。

```bash
python scripts/bench_spacedreamer_fusions.py \
    --profiles new-profiles/stack_cups-fused.json new-profiles/zipper_pulling-fused.json \
               new-profiles/plug_in_charger-fused.json \
    --observations "$FFN/observations" "$W2/observations" \
    --reference "$FFN/evaluation" --out new-validation
```

`--reference` 会核对 BF16 的模型身份、输入哈希、种子顺序和种子 0 的动作，再算相对示教误差。换板后若随机噪声不同或测试观察集不同，先在目标板用同一批输入和噪声重建 BF16 对照。省略此参数可单独测速，此时没有 A 层通过结论。每次指定新的输出目录，避免与旧记录混用。

对单个任务做 20 Hz 录像回放，下面以叠杯子为例。`CONTRACT` 指向 `baseline/configs/spacedreamer/prediction.json`，`VDA` 指向 `metric_video_depth_anything_vitb.pth`。程序只读取录像，没有机器人控制接口。

```bash
episode=${EPISODE:?Set EPISODE to the local recording stem}
python scripts/bench_spacedreamer_replay.py \
    --profile new-profiles/stack_cups-fused.json \
    --bag "$W2/mcaps/stack_cups/$episode/$episode.mcap" \
    --contract "$CONTRACT" --vda "$VDA" --count 8 \
    --modes concurrent on_demand staggered --stagger-rows 8 \
    --horizons 8 24 32 --out cups-replay.json
```

`complete=true` 表示选择的模式全部完成。`policy_s` 为 Qi 工作线程计算时间，`submit_to_ready_s` 从请求提交到结果可用，`age_s` 从录像画面时间到预测就绪。三项都未覆盖网络、控制器检查和实际命令发布。模拟器只按动作到达时间计算耗尽次数，未执行预测过期拒绝或真实调度器的停稳逻辑。按需和错峰均使用高优先级策略流，变化包含 VDA 更新频度与调度优先级。错峰的 8 行指每次返回后预留 0.4 秒刷新深度，与同时分析的可执行行数相互独立。

## 接入范围与回退

| 配置后缀 | 计算路径 | 用途 |
|---|---|---|
| `-bf16` | 全量 BF16 + CUDA Graph | 保留原精度的速度对照 |
| `-previous` | Sparse-WAM + 原生量化 + Graph | 第三周路径，隔离本周新增融合的收益 |
| `-fused` | 上述路径 + 稀疏读写与两处 FFN 融合 | 本周开发板候选 |

在 `EngineConfig.read(profile).load()` 入口切换整份配置。新开关均位于 `reuse.parameters`。旧配置默认不启用新增融合。`fused_sparse=true` 采用原位置旋转与短序列写回，要求 `keep<64`。`fused_ffn` 可用 `none`、`adaln`、`gate`、`both`，后面三项需要 30 个视频块的前后两层均为原生 SteerQuant。缺失校准位点会报错。更换配置、位宽或任务后重新建引擎并预热。

若扩大到注意力或动作分支，先确认新权重的格式、任务、模型哈希、位宽、四步索引和校准范围。每一份新权重先对比关闭与启用融合两条路径，再重测误差、掩码和回放。当前结果仅覆盖上述 60 个线性层。新权重若混合 W4 和 W8，须单独适配加载器，当前单份配置按同一权重位宽加载。

源代码补丁基于 `357f2b4`，供另一份干净的同版源码使用。当前项目的 `qi-spacedreamer-dense` 已包含这些改动，无需重复应用。需重新编译时，在同版源码中设置 `QI_CUTLASS_DIR` 为包含 `include/cutlass/cutlass.h` 的目录，使用匹配目标板的 Torch 和编译链。

```bash
QI_BUILD_INT8_W8A8=0 QI_BUILD_ORIN_OPS=1 QI_BUILD_STEERQUANT=1 \
TORCH_CUDA_ARCH_LIST=8.7 MAX_JOBS=2 python setup.py bdist_wheel
```

用户后续集成到真机时，先在只预测、无动作发布的模式核对输入、初始噪声、输出、策略标识及原有安全检查。现场仍按实际的预测有效期和执行行数判断。当前只比较同条件 BF16 与候选的速度、断流、过期和等待时间，暂不安排成功率测试。
