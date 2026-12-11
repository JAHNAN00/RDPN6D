"""Assert smoke-test artifacts and write a machine-readable result."""
import json
from pathlib import Path
import pickle

import numpy as np
import torch


def main():
    root = Path("output/local_smoke")
    environment = json.loads(Path("output/setup/environment-check.json").read_text())
    results = {"environment": environment, "inference": {}}
    for name, directory in [
        ("official_checkpoint", root / "official_inference"),
        ("after_training", root / "train"),
        ("reloaded_checkpoint", root / "reload_inference"),
    ]:
        paths = list(directory.rglob("*_preds.pkl"))
        assert len(paths) == 1, (name, paths)
        with paths[0].open("rb") as handle:
            predictions = pickle.load(handle)
        poses = list(predictions["ape"].values())
        assert len(poses) == 4, (name, len(poses))
        for pose in poses:
            assert np.asarray(pose["R"]).shape == (3, 3)
            assert np.asarray(pose["t"]).shape == (3,)
            assert np.isfinite(pose["R"]).all() and np.isfinite(pose["t"]).all()
            np.testing.assert_allclose(pose["R"] @ pose["R"].T, np.eye(3), atol=1e-4)
        results["inference"][name] = {"status": "PASS", "frames": len(poses), "predictions": str(paths[0])}
        if name == "official_checkpoint":
            recall_path, = directory.rglob("*_recalls.pkl")
            with recall_path.open("rb") as handle:
                recall = pickle.load(handle)["ape"]["ad_10"]
            assert len(recall) == 4 and all(recall), "Official ape accuracy regression; check mask attention and preprocessing"
            results["inference"][name]["adds_0_1d_recall_percent"] = float(np.mean(recall) * 100)
    checkpoint_path = root / "train/model_final.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert checkpoint["iteration"] == 7, checkpoint["iteration"]
    assert checkpoint["optimizer"]["state"], "Optimizer state is empty"
    assert checkpoint["scheduler"], "Scheduler state is empty"
    for key, value in checkpoint["model"].items():
        assert torch.isfinite(value).all(), key
    metrics = [json.loads(line) for line in (root / "train/metrics.json").read_text().splitlines()]
    assert metrics and metrics[-1]["iteration"] == 7, metrics
    assert all(np.isfinite(row["total_loss"]).all() for row in metrics)
    last_loss = metrics[-1]["total_loss"]
    # MyJSONWriter stores scalars as [smoothed_value, iteration].
    if isinstance(last_loss, list):
        last_loss = last_loss[0]
    results["training"] = {
        "status": "PASS", "batch_size": 2, "steps": 8,
        "last_total_loss": last_loss,
        "checkpoint": str(checkpoint_path), "checkpoint_finite": True,
        "optimizer_state_saved": True, "scheduler_state_saved": True,
    }
    # Reloaded inference must reproduce the predictions made immediately after training.
    paths = [next((root / name).rglob("*_preds.pkl")) for name in ["train", "reload_inference"]]
    with paths[0].open("rb") as handle:
        first = pickle.load(handle)["ape"]
    with paths[1].open("rb") as handle:
        second = pickle.load(handle)["ape"]
    assert first.keys() == second.keys()
    for key in first:
        for field in ["R", "t"]:
            np.testing.assert_allclose(first[key][field], second[key][field], atol=1e-5, rtol=1e-5)
    results["checkpoint_reload"] = "PASS"
    results["scope"] = "LM ape, GT bounding boxes, 4 inference frames, 16 real training frames; FP32"
    destination = root / "verification.json"
    destination.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
