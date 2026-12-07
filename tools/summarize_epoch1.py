"""Summarize a completed full LM13 epoch and checkpoint evaluation."""
import argparse
import csv
import json
from pathlib import Path
import pickle
import re

import numpy as np
import torch
from mmcv import Config


def scalar(value):
    return float(value[0] if isinstance(value, list) else value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output/local_epoch1/lm13")
    args = parser.parse_args()
    root = Path(args.output_dir)
    config_path = root / "lm13_epoch1.py"
    cfg = Config.fromfile(str(config_path))
    batch_size = cfg.SOLVER.IMS_PER_BATCH
    assert cfg.SOLVER.TOTAL_EPOCHS == 1, cfg.SOLVER.TOTAL_EPOCHS
    status = json.loads((root / "run-status.json").read_text())
    assert status["stage"] == "complete", status
    train_log = (root / "training.log").read_text(errors="replace")
    dataset_size = int(re.search(r"dataset length:\s+(\d+)", train_log)[1])
    expected_steps = int(re.search(r"total iters:\s+(\d+)", train_log)[1])
    checkpoint = torch.load(root / "model_final.pth", map_location="cpu")
    steps = checkpoint["iteration"] + 1
    assert steps == expected_steps == dataset_size // batch_size, (steps, expected_steps, dataset_size, batch_size)
    assert checkpoint["optimizer"]["state"]
    assert all(torch.isfinite(t).all().item() for t in checkpoint["model"].values())
    del checkpoint
    metrics = [json.loads(line) for line in (root / "metrics.json").read_text().splitlines()]
    losses = [scalar(row["total_loss"]) for row in metrics if "total_loss" in row]
    assert losses and np.isfinite(losses).all()
    assert metrics[-1]["iteration"] == steps - 1
    prediction_path, = root.rglob("*_preds.pkl")
    with prediction_path.open("rb") as f:
        predictions = pickle.load(f)
    assert len(predictions) == 13, list(predictions)
    counts = {name: len(poses) for name, poses in predictions.items()}
    unique_images = set()
    for poses in predictions.values():
        unique_images.update(poses)
        for pose in poses.values():
            assert np.isfinite(pose["R"]).all() and np.isfinite(pose["t"]).all()
            np.testing.assert_allclose(pose["R"] @ pose["R"].T, np.eye(3), atol=1e-4)
    recall_path, = root.rglob("*_recalls.pkl")
    with recall_path.open("rb") as f:
        recalls = pickle.load(f)
    # The upstream evaluator leaves adi_error from the previous object in its
    # symmetric branch. For these LM objects ad_10 already uses the correct ADI.
    for name in ("eggbox", "glue"):
        if name in recalls:
            recalls[name]["adi_10"] = recalls[name]["ad_10"]
    recall_percent = {
        name: {key: float(np.mean(values) * 100) for key, values in row.items()}
        for name, row in recalls.items()
    }
    macro_recall = {key: float(np.mean([row[key] for row in recall_percent.values()]))
                    for key in next(iter(recall_percent.values()))}
    memory = re.findall(r"max_mem:\s+(\d+)M", train_log)
    with (root / "gpu.csv").open() as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    gpu_peak = max(int(row["memory.used [MiB]"].split()[0]) for row in rows)
    result = {
        "status": "PASS", "run": status,
        "config": str(config_path),
        "initialization": "ResNet34 ImageNet backbone; pose heads randomly initialized",
        "training": {
            "epochs": 1, "dataset_samples": dataset_size, "batch_size": batch_size,
            "optimizer_steps": steps, "precision": "FP32",
            "first_logged_smoothed_loss": losses[0], "last_logged_smoothed_loss": losses[-1],
            "pytorch_peak_memory_mib": int(memory[-1]) if memory else None,
            "nvidia_smi_peak_memory_mib_including_desktop": gpu_peak,
            "checkpoint": str(root / "model_final.pth"),
        },
        "inference": {
            "dataset": "lm_13_test", "bounding_boxes": "bbox_faster_all.json (estimated)",
            "images_with_predictions": len(unique_images), "predicted_poses": sum(counts.values()),
            "poses_per_object": counts, "all_poses_finite": True,
            "macro_recall_percent": macro_recall, "recall_percent_per_object": recall_percent,
            "metric_note": "Summary corrects upstream adi_10 for eggbox/glue using their ad_10 (ADI for symmetric objects); raw evaluator artifacts are preserved. ADD(S) ad_10 is unchanged.",
            "predictions": str(prediction_path),
        },
    }
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "inference"}, indent=2))
    print(json.dumps({"inference": {key: value for key, value in result["inference"].items()
                                   if key != "recall_percent_per_object"}}, indent=2))


if __name__ == "__main__":
    main()
