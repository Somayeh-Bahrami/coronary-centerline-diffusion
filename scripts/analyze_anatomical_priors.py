"""TRAIN-only anatomical-prior baselines evaluated on VAL.

Baselines:
  1) Vessel-class mean sequence (LCA/RCA), built from TRAIN only.
  2) Oracle nearest TRAIN centerline, selected using VAL GT geometry.

The second baseline is explicitly non-deployable and is reported only as an
anatomical-prior control. TEST is never accessed. CPU-only.

Both baselines are scored with the same metrics as the model
(src/coronarycl/metrics.py: evaluate_case, 5x broken-edge threshold).

Usage (run from the repository root):
    python scripts/analyze_anatomical_priors.py --self-test
    python scripts/analyze_anatomical_priors.py \
        --data data/processed/ds105_full \
        --edge-cache artifacts/dfs_edge_cache

Outputs (default folder: analyze_anatomical_priors_output/):
    anatomical_prior_per_sample.csv, oracle_retrieval_selections.csv,
    anatomical_prior_report.json, anatomical_prior_predictions.npz
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


METRIC_KEYS = (
    "chamfer_l2", "hd95_mm", "overlap@1.0mm", "overlap@2.0mm",
    "overlap@5.0mm", "edge_continuity_5x", "broken_edge_fraction_5x",
    "largest_connected_component_fraction_5x", "tree_length_ratio",
    "out_of_crop_fraction", "radius_mae_mm", "radius_rmse_mm",
    "radius_bias_mm", "radius_correlation",
    "radius_out_of_train_range_fraction",
)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resample_curve(points, count):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3 or len(points) == 0 or count <= 0:
        raise ValueError("points must be non-empty (N,3+) and count positive")
    if len(points) == 1:
        return np.repeat(points, count, axis=0)
    segment = np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment)])
    if cumulative[-1] <= 0:
        return np.repeat(points[:1], count, axis=0)
    target = np.linspace(0.0, cumulative[-1], count)
    return np.stack([
        np.interp(target, cumulative, points[:, axis])
        for axis in range(points.shape[1])
    ], axis=1)


def load_curve(data, sample):
    with np.load(data / f"{sample}.npz", allow_pickle=False) as archive:
        mask = archive["centerline_mask"].astype(bool)
        curve = archive["centerline"][mask, :4].astype(np.float64)
        return {
            "sample": sample, "patient": str(archive["patient_id"]),
            "vessel": str(archive["vessel"]), "curve": curve,
            "sVoxel": archive["sVoxel"].astype(np.float64),
            "iso_mm": float(archive["iso_mm"]),
        }


def pointset_chamfer(left, right):
    return float(cKDTree(right).query(left)[0].mean()
                 + cKDTree(left).query(right)[0].mean())


def radius_metrics(predicted, ground_truth):
    predicted = np.asarray(predicted, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    error = predicted - ground_truth
    correlation = float("nan")
    if np.std(predicted) > 0 and np.std(ground_truth) > 0:
        correlation = float(np.corrcoef(predicted, ground_truth)[0, 1])
    return {
        "radius_mae_mm": float(np.mean(np.abs(error))),
        "radius_rmse_mm": float(np.sqrt(np.mean(error ** 2))),
        "radius_bias_mm": float(np.mean(error)),
        "radius_correlation": correlation,
    }


def metric_row(label, item, prediction, edges, radius_bounds, evaluate_case, crop_bounds_mm):
    gt = item["curve"]
    lower, upper = crop_bounds_mm(item["sVoxel"], item["iso_mm"])
    result = evaluate_case(
        prediction[:, :3], gt[:, :3], thresholds=(1.0, 2.0, 5.0),
        edges=edges, xyz_lower_mm=lower, xyz_upper_mm=upper,
        discontinuity_factor=5.0,
    )
    result.update(radius_metrics(prediction[:, 3], gt[:, 3]))
    result["radius_out_of_train_range_fraction"] = float(np.mean(
        (prediction[:, 3] < radius_bounds[0]) | (prediction[:, 3] > radius_bounds[1])))
    return {"baseline": label, "sample": item["sample"],
            "patient": item["patient"], "vessel": item["vessel"], **result}


def patient_values(rows, baseline, vessel, metric):
    grouped = defaultdict(list)
    for row in rows:
        if row["baseline"] != baseline or (vessel != "all" and row["vessel"] != vessel):
            continue
        value = float(row[metric])
        if np.isfinite(value):
            grouped[row["patient"]].append(value)
    return {patient: float(np.mean(values)) for patient, values in grouped.items()}


def mean_ci(values, bootstrap, rng):
    array = np.asarray(list(values.values()), dtype=np.float64)
    draws = array[rng.integers(0, len(array), size=(bootstrap, len(array)))].mean(axis=1)
    return {"n_patients": len(array), "equal_patient_mean": float(array.mean()),
            "bootstrap_ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}


def paired_delta(reference, candidate, bootstrap, rng):
    patients = sorted(set(reference) & set(candidate))
    delta = np.asarray([candidate[p] - reference[p] for p in patients])
    draws = delta[rng.integers(0, len(delta), size=(bootstrap, len(delta)))].mean(axis=1)
    return {"n_paired_patients": len(patients), "mean_delta": float(delta.mean()),
            "bootstrap_ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}


def self_test():
    line = np.asarray([[0., 0, 0, 1], [1., 0, 0, 2], [3., 0, 0, 4]])
    out = resample_curve(line, 7)
    assert out.shape == (7, 4)
    assert np.allclose(out[[0, -1]], line[[0, -1]])
    assert pointset_chamfer(line[:, :3], line[:, :3]) == 0
    print("self-tests passed")


def main():
    parser = argparse.ArgumentParser(description="TRAIN-only anatomical-prior baselines on VAL.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1],
                        help="repository root (default: the folder above scripts/)")
    parser.add_argument("--data", type=Path,
                        help="packaged dataset folder from build_dataset_v3.py")
    parser.add_argument("--edge-cache", type=Path,
                        help="canonical edge cache from scripts/build_edge_cache.py")
    parser.add_argument("--template-points", type=int, default=256,
                        help="points used to build each class-mean template")
    parser.add_argument("--retrieval-points", type=int, default=128,
                        help="points used for oracle nearest-train retrieval")
    parser.add_argument("--bootstrap", type=int, default=10_000,
                        help="patient-level bootstrap replicates")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(f"{Path(__file__).stem}_output"),
                        help="output folder (default: analyze_anatomical_priors_output)")
    parser.add_argument("--self-test", action="store_true",
                        help="run built-in checks on a small hand-made curve")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        if args.data is None:
            return
    if args.data is None or args.edge_cache is None:
        parser.error("--data and --edge-cache are required")
    args.repo, args.data = args.repo.resolve(), args.data.resolve()
    # Accept the cache directory or the edges_v1.npz file, like ddim_eval.py.
    args.edge_cache = args.edge_cache.expanduser().resolve()
    if args.edge_cache.is_dir():
        args.edge_cache = args.edge_cache / "edges_v1.npz"
    if not args.edge_cache.is_file():
        raise FileNotFoundError(f"canonical edge cache not found: {args.edge_cache}")
    sys.path.insert(0, str(args.repo))
    from src.coronarycl.dataset_v3_1 import list_samples
    from src.coronarycl.edge_coherence import load_edge_cache
    from src.coronarycl.metrics import crop_bounds_mm, evaluate_case

    train_ids = list_samples(args.data, "train")
    val_ids = list_samples(args.data, "val")
    edge_map, edge_meta = load_edge_cache(args.edge_cache, args.data, val_ids)
    train = [load_curve(args.data, sample) for sample in train_ids]
    val = [load_curve(args.data, sample) for sample in val_ids]
    if set(item["vessel"] for item in train) != {"LCA", "RCA"}:
        raise AssertionError("TRAIN does not contain both vessel classes")

    radius_all = np.concatenate([item["curve"][:, 3] for item in train])
    radius_bounds = (float(radius_all.min()), float(radius_all.max()))
    radius_mean = float(radius_all.mean())
    by_vessel = {vessel: [item for item in train if item["vessel"] == vessel]
                 for vessel in ("LCA", "RCA")}
    templates = {}
    retrieval = {}
    retrieval_trees = {}
    for vessel, items in by_vessel.items():
        templates[vessel] = np.mean(np.stack([
            resample_curve(item["curve"][:, :3], args.template_points) for item in items
        ]), axis=0)
        retrieval[vessel] = np.stack([
            resample_curve(item["curve"][:, :3], args.retrieval_points) for item in items
        ])
        retrieval_trees[vessel] = [cKDTree(points) for points in retrieval[vessel]]

    rows, predictions, selections = [], {}, []
    for index, item in enumerate(val, start=1):
        count, vessel = len(item["curve"]), item["vessel"]
        mean_xyz = resample_curve(templates[vessel], count)
        mean_pred = np.concatenate([
            mean_xyz, np.full((count, 1), radius_mean, dtype=np.float64)], axis=1)
        rows.append(metric_row("class_mean", item, mean_pred, edge_map[item["sample"]],
                               radius_bounds, evaluate_case, crop_bounds_mm))
        predictions[f"class_mean__{item['sample']}"] = mean_pred.astype(np.float32)

        query = resample_curve(item["curve"][:, :3], args.retrieval_points)
        query_tree = cKDTree(query)
        candidates = retrieval[vessel]
        distances = np.asarray([
            query_tree.query(candidate)[0].mean()
            + retrieval_trees[vessel][candidate_index].query(query)[0].mean()
            for candidate_index, candidate in enumerate(candidates)
        ])
        nearest_index = int(np.argmin(distances))
        nearest_item = by_vessel[vessel][nearest_index]
        nearest_pred = resample_curve(nearest_item["curve"], count)
        rows.append(metric_row("oracle_nearest_train", item, nearest_pred,
                               edge_map[item["sample"]], radius_bounds,
                               evaluate_case, crop_bounds_mm))
        predictions[f"oracle_nearest_train__{item['sample']}"] = nearest_pred.astype(np.float32)
        predictions.setdefault(f"gt__{item['sample']}", item["curve"].astype(np.float32))
        predictions.setdefault(f"edges__{item['sample']}",
                               np.asarray(edge_map[item["sample"]], dtype=np.int32))
        selections.append({"sample": item["sample"], "patient": item["patient"],
                           "vessel": vessel, "nearest_train_sample": nearest_item["sample"],
                           "retrieval_chamfer_128": float(distances[nearest_index])})
        if index % 20 == 0 or index == len(val):
            print(f"processed {index}/{len(val)}", flush=True)

    baselines = ("class_mean", "oracle_nearest_train")
    report = {"protocol": {
        "split": "val", "test_accessed": False,
        "repo_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip(),
        "train_samples": len(train_ids), "val_samples": len(val_ids),
        "selection_leakage": {
            "class_mean": "TRAIN only; vessel class supplied",
            "oracle_nearest_train": "VAL GT geometry used for retrieval; non-deployable oracle control",
        },
        "sequence_resampling": "arc length along stored DFS sequence",
        "template_points": args.template_points,
        "retrieval_points": args.retrieval_points,
        "edge_cache_sha256": sha256(args.edge_cache),
        "edge_cache_verified_samples": edge_meta["n_verified"],
        "bootstrap_unit": "patient", "bootstrap_replicates": args.bootstrap,
    }, "summary": {}, "paired_oracle_minus_mean": {}}
    for vessel in ("all", "LCA", "RCA"):
        report["summary"][vessel] = {}
        report["paired_oracle_minus_mean"][vessel] = {}
        for baseline in baselines:
            report["summary"][vessel][baseline] = {}
            for metric in METRIC_KEYS:
                values = patient_values(rows, baseline, vessel, metric)
                report["summary"][vessel][baseline][metric] = mean_ci(
                    values, args.bootstrap, np.random.default_rng(20260924))
        for metric in METRIC_KEYS:
            report["paired_oracle_minus_mean"][vessel][metric] = paired_delta(
                patient_values(rows, "class_mean", vessel, metric),
                patient_values(rows, "oracle_nearest_train", vessel, metric),
                args.bootstrap, np.random.default_rng(20260925))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "anatomical_prior_per_sample.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (args.out_dir / "oracle_retrieval_selections.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selections[0]))
        writer.writeheader(); writer.writerows(selections)
    (args.out_dir / "anatomical_prior_report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.out_dir / "anatomical_prior_predictions.npz", **predictions)
    print("baseline               Chamfer    HD95     Ot2     LCC    length")
    for baseline in baselines:
        values = report["summary"]["all"][baseline]
        get = lambda key: values[key]["equal_patient_mean"]
        print(f"{baseline:22s} {get('chamfer_l2'):8.2f} {get('hd95_mm'):8.2f} "
              f"{get('overlap@2.0mm'):7.3f} {get('largest_connected_component_fraction_5x'):7.3f} "
              f"{get('tree_length_ratio'):9.3f}")
    print(f"wrote {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
