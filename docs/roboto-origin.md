# ROBOTO ORIGIN 倒地起身与全身跟踪

基于 [PartyMimic](https://github.com/Roboparty/PartyMimic) 的 RoboParty ROBOTO ORIGIN（`rpo`）仿真扩展，由 darkarc 开发。策略在行走中受扰倒地后等待落稳，起身并连续站稳后接回全身动作跟踪。Viser 使用官方完整 URDF 渲染机器人和半透明参考动作，可切换数据集、参考动作和目标轨迹。

## 环境与机器人资产

在 Linux x86-64 或 WSL2 中使用带 CUDA 的 NVIDIA GPU。验证环境为 Python 3.12、PyTorch 2.9.0（CUDA 12.8）、MuJoCo 3.11.0、MuJoCo Warp 与 mjlab 1.6.0。以下命令均从源码根目录运行。

```bash
uv sync --frozen --python 3.12

git clone --filter=blob:none --sparse https://github.com/Roboparty/GMR.git ../GMR-RoboParty
git -C ../GMR-RoboParty sparse-checkout set assets/rpo general_motion_retargeting
git -C ../GMR-RoboParty checkout f7bfaead0d0b896e6b74a64bc6948ca8b09d420b
export PARTYMIMIC_RPO_ASSETS="$(realpath ../GMR-RoboParty/assets/rpo)"
```

已有 GMR 时可直接设置 `PARTYMIMIC_RPO_ASSETS`。该目录需要 `rpo.xml`、`rpo.urdf` 和 `meshes/`。策略按 MJCF 的 23 个关节顺序运行，Viser 按完整 URDF 显示 24 个网格。

## 准备参考动作

从 [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/tree/master/lafan1) 获取官方 `lafan1.zip`，将 BVH 解压到单独目录。转换器使用 RoboParty GMR 的 `bvh_lafan1_to_rpo.json`，输出 50 Hz 的 ROBOTO ORIGIN `.npz`。已有这些 `.npz` 时可直接用于演示。

```bash
uv pip install --target ../GMR-RoboParty/.deps \
  'mink==1.4.0' 'qpsolvers==4.13.0' 'daqp==0.12.0' \
  'loop-rate-limiters==1.2.0' --no-deps

DATA_ROOT="$(realpath -m ../datasets)"
.venv/bin/python tools/data/rpo_lafan1.py \
  --gmr ../GMR-RoboParty --source /path/to/extracted/bvh \
  --out "$DATA_ROOT/roboto-origin-lafan1" --workers 4
.venv/bin/python tools/data/rpo_prepare_training.py --data-root "$DATA_ROOT"
```

只想播放推倒起身预设时，可以将 `walk4_subject1.bvh` 解压到单独目录，将该目录传给转换器的 `--source`，然后直接启动 Viser。完整数据包括 77 段 LAFAN1 动作。训练数据脚本另按 G1 旧实验使用的片段和帧区间生成 8 段 ORIGIN 起身示范，末尾各保持 38 帧。帧区间已记录在 `manifests/rpo/`。

## 启动 Viser

将 `roboto-origin-recovery.pt` 和对应的 `SHA256SUMS` 放在 `weights/`。如果权重存放在别处，可以用 `--checkpoint` 传入路径。推理文件来自最终训练第 240 次迭代，包含策略和配置，约 35 MB。

```bash
(cd weights && sha256sum -c SHA256SUMS)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/viser_rpo.py \
  --data-root "$DATA_ROOT" --port 8088
```

点击「复现推倒起身」运行固定预设。也可以选择动作、开启播放后点击「推一下」。选择其它片段时，场景中的蓝色目标轨迹随之更新。[打开 Viser](http://127.0.0.1:8088)

推理默认启用低位卡住时的镜像重试，并在全过程使用 60% 的关节正机械功率上限。该比例是相对于仿真关节功率上限的设定。功率约束在物理子步中实施。

## 训练

`src/partymimic/rpo/` 定义机器人，`src/partymimic/train.py` 实现训练，`scripts/train_rpo.sh` 记录各阶段的调用参数。下面的命令按训练顺序使用上一阶段的 `last.pt` 初始化。最终阶段叠加承重连续性与脚底姿态项，对手撑地向脚承重的过程做微调。

```bash
run_root=logs/roboto-origin
previous=
for stage in bootstrap lafan1 power60 g1-demos human support sole; do
  init=()
  if [[ -n $previous ]]; then init=("$run_root/$previous/last.pt"); fi
  bash scripts/train_rpo.sh "$stage" "$DATA_ROOT" "$run_root/$stage" "${init[@]}" || break
  previous=$stage
done
```

| 阶段 | 迭代 | 参考数据及作用 |
| --- | ---: | --- |
| `bootstrap` | 2400 | 行走和 7 段早期起身切片，初始化起身与跟踪 |
| `lafan1` | 2400 | 77 段 LAFAN1 与早期起身切片，扩大全身跟踪动作覆盖 |
| `power60` | 1200 | 加入 AMP 与 60% 功率上限 |
| `g1-demos` | 1200 | 使用 77 段全量动作和 8 段 G1 同源起身切片 |
| `human` | 1200 | 加入动作形态和起身速度约束 |
| `support` | 160 | 加入承重连续性目标 |
| `sole` | 240 | 保留承重项并加入脚底姿态目标 |

训练命令基于实际运行参数整理。仿真验收以经过验证的推理权重为准。此次交付验证了数据流水线和推理入口，完整的七阶段训练尚未重新执行。

## 仿真结果

固定预设在仿真时间 5.54 秒站稳，6.02 秒确认接回跟踪。4 个手动推倒回放中，基线与最终版均接回跟踪。配对平均累计失载从 167.5 降至 147.5 ms，最长单次失载从 96.25 降至 75 ms，脚底滑移从 12.25 降至 9.72 cm。在 96 个留出工况里的 86 个共同成功样本中，累计失载均值从 177.15 升至 188.72 ms。当前实测范围为仿真。

## 来源与许可

源码沿用 PartyMimic 的 MIT 许可，并保留上游第三方声明。完整机器人资产由 RoboParty GMR 提供。源码包通过上面的步骤获取资产和数据。[PartyMimic](https://github.com/Roboparty/PartyMimic) · [RoboParty GMR](https://github.com/Roboparty/GMR) · [第三方声明](../THIRD_PARTY_NOTICES.md)

原始 LAFAN1 数据采用 CC BY-NC-ND 4.0。重定向后的动作在本地生成。权重以 LAFAN1 为训练来源单独交付，源码的 MIT 许可适用于代码。公开上传权重前，需确认训练数据条款对该权重再分发的适用范围。[LAFAN1 数据与许可](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)
