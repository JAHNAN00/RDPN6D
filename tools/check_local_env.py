"""Check local CUDA kernels, FPS and RDPN dependencies (run from project root)."""
import importlib
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torchvision
import detectron2
from detectron2 import _C
from detectron2.layers import nms_rotated
from core.csrc.fps.fps_utils import farthest_point_sampling


def main():
    for module in [
        "mmcv.runner", "pytorch_lightning.lite", "open3d", "imgaug",
        "transforms3d", "tensorboardX", "core.gdrn_modeling.main_gdrn",
    ]:
        importlib.import_module(module)
    assert torch.cuda.is_available(), "CUDA is unavailable"
    assert _C.get_cuda_version().startswith("CUDA "), "Detectron2 was built without CUDA"
    x = torch.randn(2, 3, 32, 32, device="cuda", requires_grad=True)
    conv = torch.nn.Conv2d(3, 8, 3).cuda()
    loss = conv(x).square().mean()
    loss.backward()
    assert torch.isfinite(x.grad).all()
    boxes = torch.tensor(
        [[0, 0, 2, 2, 0], [0, 0, 2, 2, 0], [10, 10, 2, 2, 0]],
        device="cuda", dtype=torch.float32,
    )
    keep = nms_rotated(boxes, torch.tensor([0.9, 0.8, 0.7], device="cuda"), 0.5)
    assert keep.tolist() == [0, 2], keep
    points = np.random.default_rng(42).random((100, 3)).astype(np.float32)
    fps = farthest_point_sampling(points, 8, init_center=True)
    assert fps.shape == (8, 3) and np.isfinite(fps).all()
    dataset = Path("datasets").resolve(strict=True)
    for path in [
        "BOP_DATASETS/lm/models/fps_points.pkl",
        "BOP_DATASETS/lm/test/000001/rgb/000004.png",
        "BOP_DATASETS/lm/test/000001/depth/000004.png",
        "BOP_DATASETS/lm/test/xyz_crop/000001/000004_000000.pkl",
        "BOP_DATASETS/lm/train_pbr/000000/scene_gt.json",
        "BOP_DATASETS/lmo/test/000002/scene_gt.json",
        "lm_imgn/image_set", "VOCdevkit/VOC2012/JPEGImages",
    ]:
        assert (dataset / path).exists(), path
    training_ids = Path("configs/local/ape_train.lst").read_text().split()
    from PIL import Image
    for image_id in training_ids:
        xyz_path = dataset / f"BOP_DATASETS/lm/test/xyz_crop/000001/{image_id}_000000.pkl"
        with xyz_path.open("rb") as handle:
            xyz_info = pickle.load(handle)
        xyz = xyz_info["xyz_crop"]
        x1, y1, x2, y2 = xyz_info["xyxy"]
        assert xyz.shape == (y2 - y1 + 1, x2 - x1 + 1, 3), xyz_path
        assert np.isfinite(xyz).all() and np.any(xyz), xyz_path
        for kind in ["rgb", "depth"]:
            with Image.open(dataset / f"BOP_DATASETS/lm/test/000001/{kind}/{image_id}.png") as image:
                image.verify()
    result = {
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "detectron2": detectron2.__version__,
        "torch_cuda": torch.version.cuda,
        "detectron2_cuda": _C.get_cuda_version(),
        "gpu": torch.cuda.get_device_name(),
        "dataset_root": str(dataset),
        "cuda_forward_backward": "PASS", "detectron2_cuda_nms": "PASS",
        "fps": "PASS", "runtime_imports": "PASS", "data_paths": "PASS",
        "real_rgb_depth_xyz_samples_checked": len(training_ids),
    }
    destination = Path("output/setup/environment-check.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
