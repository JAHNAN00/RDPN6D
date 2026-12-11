# 故障处理

## 驱动与 CUDA

- `nvidia-smi` 报 `Driver/library version mismatch`：核对已加载内核驱动与用户态 NVIDIA 库版本。驱动升级后安排重启，再执行 `nvidia-smi` 和 CUDA 验证。
- `torch.cuda.is_available()` 为 False 或出现初始化错误 804：检查驱动、GPU 可见性、容器 GPU 映射和 `CUDA_VISIBLE_DEVICES`，修复后重跑。
- `CUDA_HOME/bin/nvcc` 缺失：安装带开发工具的 CUDA Toolkit，或更正 `CUDA_HOME`。使用 cu118 wheel 的服务器优先选择 Toolkit 11.8。
- 检查 GPU 架构支持。RTX 2080 Ti 的示例为 `TORCH_CUDA_ARCH_LIST=7.5`；其他 GPU 根据实际型号设置。新架构 GPU 部署前核对 CUDA 11.8 支持范围，升级整个软件组合后重新验证。

## Python 与编译

- 系统 Python 缺 `ensurepip`：安装对应的 `python3.10-venv`，或指定具备 `ensurepip` 的现有 Python 3.10。
- `Python.h` 缺失：安装对应解释器的开发头文件。
- Lightning 1.6.0 依赖元数据错误：检查安装环境的 pip 为 24.0，按 setup 脚本先固定 pip 再安装依赖。
- NumPy、MMCV、torchvision 等出现 API 或二进制错误：核对 `requirements.txt` 和 cu118 版本；优先在全新虚拟环境安装锁定版本。
- 官方预训练权重可以加载但精度偏低：核对权重对应的 `NUM_REGIONS`、`MASK_ATTENTION`、单对象划分和检测框文件；实验设置与指标定义以根目录 `references/` 中的官方论文及补充材料为准。
- Detectron2 提示未编译 CUDA：核对 `CUDA_HOME`、GCC/G++ 和 `FORCE_CUDA=1`，在全新 `.deps/detectron2` 工作目录按固定提交重编译。
- Detectron2 编译器版本冲突：选择 Toolkit 支持的 GCC/G++，设置 `CC`、`CXX`。内存不足时设置 `MAX_JOBS=1`。
- FPS 导入失败：阅读 `core/csrc/fps/setup.py` 后在激活的 `.venv` 中执行 `bash core/csrc/compile.sh`。上游 FPS 构建使用 PATH 中的 `gcc`；即使设置 `CC`，也要保留可用的 `gcc` 命令。
- OpenCV / Open3D 导入缺少 `libGL.so.1`、GLib、OpenMP 等共享库：安装 skill 主文件列出的系统依赖。

## 数据、权重与重跑

- `Existing datasets path differs from DATASET_ROOT`：核对现有软链接及期望目录，选择正确的数据根目录后继续。
- 缺图像、XYZ、FPS 或检测框：按 skill 的数据参考补齐，核对解压后的目录层级。先运行预检，再运行完整内容检查。
- 权重校验失败：保留日志，重新下载到临时文件，SHA256 通过后替换目标文件。
- 下载超时或 TLS 失败：检查 PyPI、`download.pytorch.org`、GitHub、Hugging Face 和 PyTorch 预训练权重域名的网络。使用服务器批准的代理、镜像或预下载文件，保留版本与 SHA256。
- 显存不足：先使用固定的 batch=2 冒烟检查；正式训练通过 `SOLVER.IMS_PER_BATCH` 按 GPU 显存调整 batch。
- 重跑 `check_local.sh`：将旧 `output/local_smoke/` 移到备份位置，避免旧预测或指标影响验收。正式训练通过 `OUTPUT_DIR` 指定新目录。

## 历史兼容信息

原本机环境使用 Toolkit 11.5、GCC/G++ 10 和 `sm_75` 编译 Detectron2，搭配 PyTorch cu118 完成过算子和端到端验证。服务器部署优先使用与 wheel 对齐的 Toolkit 11.8。

仓库已有入口兼容修复：移除缺失 `delta_full` 的启动导入、补充 `itodd_train_pbr` 注册导入、为 ResNet 调试前向加主程序保护，以及使训练入口异常返回非零退出码。模型结构与损失沿用项目实现。
