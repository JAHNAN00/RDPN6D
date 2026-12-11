# 数据与权重准备

## 下载入口

- [BOP datasets](https://bop.felk.cvut.cz/datasets/)：LM、LM-O、YCB-V 的图像、深度、场景标注和模型。
- [RDPN metadata](https://huggingface.co/NTU-AI2Lab/RDPN/tree/main/metadata)：对应数据集的图像列表、XYZ crop、FPS 等元数据。保留下载包中的相对目录，合并到对应数据集。
- [MP6D](https://github.com/yhan9848/MP6D)：MP6D 数据及其准备说明。
- [RDPN Hugging Face](https://huggingface.co/NTU-AI2Lab/RDPN)：训练权重、元数据及合成数据资源；LM13 训练需要另行准备 `lm_imgn`。
- [VOC2012 train/val](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/#devkit)：训练背景图像，解压后保留 `VOCdevkit/VOC2012/JPEGImages`。

数据体积较大，先向部署人员确认服务器已有数据的位置；缺失时按实际使用的配置下载。`scripts/setup_local.sh` 将已有数据根目录链接到仓库的 `datasets`。

## 环境验收所需数据

`tools/check_local_env.py` 和 `configs/local/lm_ape_{train,test}.json` 使用：

- `BOP_DATASETS/lm/models/`：包括 `fps_points.pkl` 及 ape 模型。
- `BOP_DATASETS/lm/image_set/`：图像列表。
- `BOP_DATASETS/lm/test/000001/`：RGB、深度、相机参数、`scene_gt.json`、`scene_gt_info.json`。
- `BOP_DATASETS/lm/test/xyz_crop/000001/`：`configs/local/ape_train.lst` 中 16 帧的 `*_000000.pkl`，包含 `xyz_crop` 和 `xyxy`。
- `BOP_DATASETS/lm/train_pbr/000000/scene_gt.json`。
- `BOP_DATASETS/lmo/test/000002/scene_gt.json`。
- `lm_imgn/image_set/`、`VOCdevkit/VOC2012/JPEGImages/`。

例如第 4 帧应包含 `rgb/000004.png`、`depth/000004.png` 和 `xyz_crop/000001/000004_000000.pkl`。样本列表以仓库内 `configs/local/*.lst` 为准。

## 完整 LM13 训练与评估

在环境验收数据基础上准备：

- LM real 训练图像与场景标注、对应 XYZ 元数据。
- `lm_imgn/` 完整合成训练集及图像列表、元数据。
- VOC2012 背景图像。
- LM 完整测试图像及标注。
- `BOP_DATASETS/lm/test/test_bboxes/bbox_faster_all.json`：预计算测试检测框。

首次运行原始 LM13 训练配置时，还会下载 ResNet34 ImageNet 骨干初始化权重；提前确认 PyTorch 权重下载网络或预置 Torch 缓存。

## 目录布局

```text
datasets/                        # 可链接到 /srv/datasets/rdpn_datasets
├── lm_imgn/
├── VOCdevkit/VOC2012/JPEGImages/
└── BOP_DATASETS/
    ├── lm/
    │   ├── lm/
    │   ├── train/
    │   ├── train_pbr/xyz_crop/
    │   ├── test/
    │   │   ├── 000001/{rgb,depth}/
    │   │   ├── xyz_crop/
    │   │   └── test_bboxes/
    │   ├── image_set/
    │   ├── models/
    │   ├── models_eval/
    │   └── test_targets_bop19.json
    ├── lmo/
    │   ├── train_pbr/xyz_crop/
    │   ├── test/test_bboxes/
    │   ├── image_set/
    │   ├── models/
    │   ├── models_eval/
    │   ├── lmo/
    │   ├── test_targets_all.json
    │   └── test_targets_bop19.json
    ├── ycbv/
    │   ├── train_real/xyz_crop/
    │   ├── train_pbr/xyz_crop/
    │   ├── test/test_bboxes/
    │   ├── image_set/
    │   ├── models/
    │   ├── models_eval/
    │   ├── models_fine/
    │   ├── ycbv/
    │   ├── test_targets_bop19.json
    │   └── test_targets_keyframe.json
    └── mp6d/
        ├── data/
        ├── data_syn_1/
        ├── data_syn_2/
        ├── image_set/
        ├── models_cad/
        ├── models_eval/
        ├── xyz_crop/
        └── mp6d_keyframe.json
```

YCB-V、MP6D 等按各自训练配置准备；环境验收使用 LM ape。官方 ape 权重由 `scripts/check_local.sh` 从 `https://huggingface.co/NTU-AI2Lab/RDPN/resolve/68d869c0f3c725a4c5210261418be3f691053dc7/checkpoints/lmso/ape.pth` 下载并校验，服务器也可预置同 SHA256 文件。
