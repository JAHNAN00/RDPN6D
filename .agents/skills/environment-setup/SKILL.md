---
name: environment-setup
description: 配置和验证 RDPN6D 的 Linux NVIDIA GPU 环境。用于首次安装、服务器部署、迁移机器、重建 Python 虚拟环境，以及排查 CUDA、Detectron2、FPS 编译或数据路径问题。
compatibility: 适用于本 RDPN6D 仓库；需要 Linux x86_64、NVIDIA GPU 与驱动、Python 3.10（venv、ensurepip、开发头文件）、CUDA Toolkit、GCC/G++、Git、curl，以及 PyPI、PyTorch、GitHub、Hugging Face 网络访问。
---

# RDPN6D 环境配置

## 工作约定

- 先确定仓库绝对路径并进入根目录；下文 shell 命令均在仓库根目录执行。skill 位于 `.agents/skills/environment-setup/`。
- 先读取本 skill，再按需读取 [数据准备](references/datasets.md)、[故障处理](references/troubleshooting.md) 和 [验证记录](references/validation.md)。安装使用仓库内已有脚本，运行前阅读相应脚本。
- 收集服务器的 Python、数据目录、CUDA Toolkit、编译器和目标 GPU 信息，使用实际路径替换示例值。保留已有数据、模型和训练产物；重建时优先使用独立的仓库副本。
- 安装、验证日志保存到 `output/`。记录本次命令、退出码和结果；每次验证使用本次生成的报告。

## 1. 确认前置条件

固定软件组合：

| 组件 | 版本 / 要求 |
| --- | --- |
| Python | 3.10，支持 `venv` / `ensurepip`，具备 `Python.h` |
| pip | 24.0，兼容 Lightning 1.6.0 的旧依赖元数据 |
| PyTorch / torchvision | 2.2.1+cu118 / 0.17.1+cu118 |
| CUDA Toolkit | 服务器优先 11.8，提供 `nvcc` 和开发库 |
| GCC / G++ | 使用该 Toolkit 支持的版本；CUDA 11.8 可选 GCC/G++ 10 |
| Detectron2 | `70f454304e1a38378200459dd2dbca0f0f4a5ab4`，源码编译 CUDA 扩展 |
| Python 依赖清单 | `requirements.txt`（含 cu118 PyTorch、NumPy 1.23.5、MMCV 1.7.2、Lightning 1.6.0） |

准备 Git、curl、make、GCC/G++、OpenMP，以及 OpenCV / Open3D 所需系统库。Ubuntu 22.04 的系统依赖示例（由管理员按实际系统执行）：

```bash
sudo apt-get update
sudo apt-get install -y git curl build-essential gcc-10 g++-10 \
  python3.10-dev python3.10-venv libgl1 libglib2.0-0 libgomp1 \
  libjpeg-dev zlib1g-dev libopenexr-dev openexr libglfw3-dev libassimp-dev
```

NVIDIA 驱动和 CUDA Toolkit 单独由服务器管理员准备。检查三处版本：`nvidia-smi` 的驱动能力、`nvcc --version` 的编译工具链，以及安装后 `torch.version.cuda` 的运行库。本项目使用 cu118 运行库。

设置本次部署参数，并在后续安装中沿用：

```bash
export PYTHON=python3.10
export DATASET_ROOT=/srv/datasets/rdpn_datasets
export CUDA_HOME=/usr/local/cuda-11.8
export CC=gcc-10 CXX=g++-10 MAX_JOBS=2
export CUDA_VISIBLE_DEVICES=0
# 通常由 PyTorch 自动检测 GPU；跨机器编译时显式指定目标架构：
# export TORCH_CUDA_ARCH_LIST=7.5  # 例如 RTX 2080 Ti
bash .agents/skills/environment-setup/scripts/preflight.sh
```

预检通过后继续。已有 `datasets` 目录或软链接时，可省略 `DATASET_ROOT`；显式设置时应指向同一目录。数据下载入口、最小检查集和完整训练集要求见 [数据准备](references/datasets.md)。预检检查目录布局，完整图像与 XYZ 内容由安装后的验证脚本检查。

## 2. 安装独立环境与扩展

阅读 `scripts/setup_local.sh`、`requirements.txt`、`core/csrc/compile.sh`，然后运行：

```bash
mkdir -p output/setup
set -o pipefail
bash scripts/setup_local.sh 2>&1 | tee output/setup/install.log
source .venv/bin/activate
python -m pip check
python -c 'import torch, torchvision; assert torch.__version__ == "2.2.1+cu118"; assert torchvision.__version__ == "0.17.1+cu118"; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
git -C .deps/detectron2 rev-parse HEAD
```

安装脚本会创建 `.venv`、固定 pip 版本、安装 cu118 PyTorch 及依赖、创建数据链接、检出固定 Detectron2 提交、编译 Detectron2 CUDA 和 FPS 扩展，并保存 `output/setup/requirements-freeze.txt`。`MAX_JOBS` 默认 2，内存充足时可提高。

若复用 `.venv`，先检查解释器版本与已安装包。切换 Python、PyTorch、Toolkit 或 GPU 架构时，使用全新环境和全新扩展源码工作目录重新编译。故障处理见 [troubleshooting.md](references/troubleshooting.md)。

## 3. 验证真实工作负载

阅读 `scripts/check_local.sh` 和 `tools/check_local_env.py`。首次执行前确认 `output/local_smoke/` 中已有结果的保留需求，将旧目录移到其他位置，随后执行：

```bash
set -o pipefail
bash scripts/check_local.sh 2>&1 | tee output/setup/check.log
```

脚本下载官方 ape 权重到 `pretrained_models/rdpn_lm_ape.pth`，并校验 SHA256：

```text
e3a443bcfba385aa6999d54eca38fd0e03efa7b25356c7237d974a2878acb700
```

验收项目：

1. `pip check` 通过；关键运行模块导入成功。
2. CUDA 卷积前向 / 反向、Detectron2 CUDA rotated NMS、C++ FPS 成功。
3. 16 组真实 RGB、深度和 XYZ 元数据完整。
4. 官方权重对 4 帧 LM ape 图像推理成功。
5. 原始入口使用 16 帧、batch=2、FP32 完成 8 次参数更新，保存模型、优化器及调度器。
6. 重载训练检查点完成 4 帧推理，预测与训练后直接推理一致。

确认命令退出码为 0，查看本次生成的：

- `output/setup/environment-check.json`：环境、CUDA 算子与数据检查。
- `output/local_smoke/verification.json`：推理、训练和重载的 `PASS` 结果。
- `output/local_smoke/{official-inference,training,reload-inference}.log`：阶段日志。
- `output/local_smoke/train/{metrics.json,model_final.pth}`：训练产物。

检查失败时记录失败阶段，按故障处理修复后重新运行。将安装、算子验证、端到端验证分别报告。

## 4. 启动正式训练

端到端检查通过后，确认 [完整数据要求](references/datasets.md)，通过项目的标准入口启动 LM13 训练。首次训练会下载 ResNet34 ImageNet 初始化权重；按 GPU 显存调整 `SOLVER.IMS_PER_BATCH`，重跑时选择新的 `OUTPUT_DIR`。

常规训练入口：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash core/gdrn_modeling/train_gdrn.sh configs/gdrn/lm/a6_cPnP_lm13.py 0 \
  --opts SOLVER.IMS_PER_BATCH=2 DATALOADER.NUM_WORKERS=2 \
         OUTPUT_DIR=output/local_train/lm13
```

需要先检查完整一轮工作负载时，在上述命令末尾追加 `SOLVER.TOTAL_EPOCHS=1`。训练产物、指标和评估结果保存在指定的输出目录。

## 5. 交付与文件管理

- 汇报仓库路径、实际安装命令、Python / PyTorch / CUDA / 编译器 / GPU、Detectron2 提交、数据根目录、各阶段结果及报告路径。
- `.venv/`、`.deps/`、`datasets/`、`pretrained_models/`、`.cache/` 和 `output/` 是本地依赖、数据或执行产物，均由 Git 忽略。
- `configs/local/*.json` 数据定义和 `*.lst` 固定样本列表随代码提交。
- 保留训练检查点和原始评估日志；清理安装重试记录、缓存及临时环境时先核对路径和保留需求。
- skill 格式按 [Agent Skills specification](https://agentskills.io/specification) 验证：在独立的 Python 3.11+ 工具环境安装官方 [skills-ref](https://github.com/agentskills/agentskills/tree/main/skills-ref)，运行 `skills-ref validate .agents/skills/environment-setup`；项目运行环境继续使用 Python 3.10。
