"""Severed mass: quantify the structural importance of broken canonical tree edges.

For each ground-truth tree edge, severed mass is the share of the tree that
would be cut off if that edge broke: min(component_size, N - component_size) / N.
An edge counts as broken when its predicted length exceeds --factor times its
ground-truth length (default 5x, matching ddim_eval.py).

Input archives are produced by ddim_eval.py --save-pred. This script never
reconstructs topology from floating-point coordinates and never accesses TEST.
CPU-only.

Usage:
    python scripts/analyze_severed_mass.py --self-test
    python scripts/analyze_severed_mass.py \
        --arm dfs=/path/to/dfs_val_predictions.npz \
        --arm optimal=/path/to/optimal_val_predictions.npz \
        --reference dfs

Outputs (default folder: analyze_severed_mass_output/):
    severed_mass_per_realization.csv, severed_mass_report.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def parse_arm(value: str):
    label, sep, filename = value.partition("=")
    if not sep or not label or not filename:
        raise argparse.ArgumentTypeError("--arm must be LABEL=predictions.npz")
    return label, Path(filename).expanduser().resolve()


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_and_seed(key: str):
    # Format written by ddim_eval.py: pred__SEED__SAMPLE_ID.
    prefix, seed, sample = key.split("__", 2)
    if prefix != "pred":
        raise ValueError(f"unexpected prediction key: {key}")
    return sample, int(seed)


def patient_and_vessel(sample: str):
    patient, sep, vessel = sample.rpartition("_")
    if not sep or vessel not in {"LCA", "RCA"}:
        raise ValueError(f"sample id must end in _LCA or _RCA: {sample}")
    return patient, vessel


def edge_severed_mass(n_nodes: int, edges):
    """Return min(component sizes)/N for each edge, preserving edge order."""
    edges = np.asarray(edges, dtype=np.int64)
    if edges.shape != (n_nodes - 1, 2):
        raise ValueError(f"expected a tree with N-1 edges; N={n_nodes}, shape={edges.shape}")
    adjacency = [[] for _ in range(n_nodes)]
    edge_lookup = {}
    for index, (left, right) in enumerate(edges):
        left, right = int(left), int(right)
        if left == right or min(left, right) < 0 or max(left, right) >= n_nodes:
            raise ValueError("invalid canonical edge")
        adjacency[left].append(right)
        adjacency[right].append(left)
        pair = (min(left, right), max(left, right))
        if pair in edge_lookup:
            raise ValueError("duplicate canonical edge")
        edge_lookup[pair] = index

    parent = np.full(n_nodes, -2, dtype=np.int64)
    parent[0] = -1
    order = []
    stack = [0]
    while stack:
        node = stack.pop()
        order.append(node)
        for other in adjacency[node]:
            if other == parent[node]:
                continue
            if parent[other] != -2:
                raise ValueError("canonical edges contain a cycle")
            parent[other] = node
            stack.append(other)
    if len(order) != n_nodes:
        raise ValueError("canonical edges are disconnected")

    subtree = np.ones(n_nodes, dtype=np.int64)
    for node in reversed(order[1:]):
        subtree[parent[node]] += subtree[node]
    result = np.empty(len(edges), dtype=np.float64)
    for node in order[1:]:
        edge_index = edge_lookup[(min(node, int(parent[node])), max(node, int(parent[node])))]
        result[edge_index] = min(int(subtree[node]), n_nodes - int(subtree[node])) / n_nodes
    return result


def realization_row(arm, sample, seed, pred, gt, edges, factor):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    if (pred.ndim != 2 or gt.ndim != 2 or len(pred) != len(gt)
            or pred.shape[1] < 3 or gt.shape[1] < 3):
        raise ValueError(f"shape mismatch for {arm}/{sample}/{seed}: {pred.shape} vs {gt.shape}")
    mass = edge_severed_mass(len(gt), edges)
    pred_length = np.linalg.norm(pred[edges[:, 0], :3] - pred[edges[:, 1], :3], axis=1)
    gt_length = np.linalg.norm(gt[edges[:, 0], :3] - gt[edges[:, 1], :3], axis=1)
    if np.any(gt_length <= 0) or not np.isfinite(pred_length).all():
        raise ValueError(f"invalid edge length for {arm}/{sample}/{seed}")
    broken = pred_length > float(factor) * gt_length
    broken_mass = mass[broken]
    patient, vessel = patient_and_vessel(sample)
    # conditional_* describes severity given a break and is null when none.
    # zero_defined_* supports paired patient comparisons and is zero when none.
    conditional_mean = float(broken_mass.mean()) if len(broken_mass) else None
    conditional_median = float(np.median(broken_mass)) if len(broken_mass) else None
    return {
        "arm": arm, "sample": sample, "patient": patient, "vessel": vessel,
        "seed": seed, "n_nodes": len(gt), "n_edges": len(edges),
        "n_broken": int(broken.sum()),
        "broken_edge_fraction": float(broken.mean()),
        "conditional_mean_severed_mass": conditional_mean,
        "conditional_median_severed_mass": conditional_median,
        "zero_defined_mean_severed_mass": conditional_mean or 0.0,
        "severed_mass_burden": float(broken_mass.sum() / len(edges)),
        "max_severed_mass": float(broken_mass.max()) if len(broken_mass) else 0.0,
    }


def load_arm(label, path, factor):
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    with np.load(path, allow_pickle=False) as archive:
        keys = sorted(key for key in archive.files if key.startswith("pred__"))
        if not keys:
            raise ValueError(f"no pred__ keys in {path}")
        for key in keys:
            sample, seed = sample_and_seed(key)
            for required in (f"gt__{sample}", f"edges__{sample}"):
                if required not in archive:
                    raise KeyError(f"missing {required} in {path}")
            rows.append(realization_row(
                label, sample, seed, archive[key], archive[f"gt__{sample}"],
                archive[f"edges__{sample}"], factor))
    return rows


def patient_values(rows, metric, vessel="all"):
    grouped = {}
    for row in rows:
        if vessel != "all" and row["vessel"] != vessel:
            continue
        grouped.setdefault(row["patient"], []).append(float(row[metric]))
    return {patient: float(np.mean(values)) for patient, values in grouped.items()}


def bootstrap_delta(reference, candidate, n_bootstrap, seed=20260923):
    patients = sorted(set(reference) & set(candidate))
    if not patients:
        raise ValueError("no paired patients")
    delta = np.asarray([candidate[p] - reference[p] for p in patients])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n_bootstrap, len(delta)))
    draws = delta[indices].mean(axis=1)
    return {"n_paired_patients": len(patients), "mean_delta": float(delta.mean()),
            "bootstrap_ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}


def arm_summary(rows, vessel):
    selected = [r for r in rows if vessel == "all" or r["vessel"] == vessel]
    conditional = [r["conditional_mean_severed_mass"] for r in selected
                   if r["conditional_mean_severed_mass"] is not None]
    patient_burden = patient_values(selected, "severed_mass_burden", vessel)
    patient_zero_mean = patient_values(selected, "zero_defined_mean_severed_mass", vessel)
    return {
        "n_realizations": len(selected),
        "n_patients": len(patient_burden),
        "total_broken_edges": int(sum(r["n_broken"] for r in selected)),
        "total_edges": int(sum(r["n_edges"] for r in selected)),
        "broken_edge_fraction_edge_weighted": float(
            sum(r["n_broken"] for r in selected) / sum(r["n_edges"] for r in selected)),
        "mean_severed_mass_conditional_on_at_least_one_break": float(np.mean(conditional)),
        "median_severed_mass_conditional_on_at_least_one_break": float(np.median(conditional)),
        "patient_equal_zero_defined_mean_severed_mass": float(np.mean(list(patient_zero_mean.values()))),
        "patient_equal_severed_mass_burden": float(np.mean(list(patient_burden.values()))),
    }


def self_test():
    path_edges = np.asarray([[0, 1], [1, 2], [2, 3], [3, 4]])
    assert np.allclose(edge_severed_mass(5, path_edges), [0.2, 0.4, 0.4, 0.2])
    star_edges = np.asarray([[0, 1], [0, 2], [0, 3]])
    assert np.allclose(edge_severed_mass(4, star_edges), 0.25)
    print("self-tests passed")


def main():
    parser = argparse.ArgumentParser(description="Severed-mass analysis of broken tree edges.")
    parser.add_argument("--arm", action="append", type=parse_arm,
                        help="LABEL=predictions.npz from ddim_eval.py --save-pred (repeatable)")
    parser.add_argument("--reference", default="dfs",
                        help="arm label used as the paired reference")
    parser.add_argument("--factor", type=float, default=5.0,
                        help="broken-edge threshold as a multiple of GT edge length")
    parser.add_argument("--bootstrap", type=int, default=10_000,
                        help="patient-level bootstrap replicates")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(f"{Path(__file__).stem}_output"),
                        help="output folder (default: analyze_severed_mass_output)")
    parser.add_argument("--self-test", action="store_true",
                        help="run built-in checks on small hand-made trees")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        if not args.arm:
            return
    if not args.arm:
        parser.error("at least one --arm LABEL=predictions.npz is required")
    if args.factor <= 1:
        raise ValueError("factor must exceed 1")
    arms = dict(args.arm)
    if len(arms) != len(args.arm) or args.reference not in arms:
        raise ValueError("arm labels must be unique and include --reference")
    rows_by_arm = {label: load_arm(label, path, args.factor) for label, path in arms.items()}
    identity = {(r["sample"], r["seed"]) for r in rows_by_arm[args.reference]}
    for label, rows in rows_by_arm.items():
        if {(r["sample"], r["seed"]) for r in rows} != identity:
            raise ValueError(f"{label} does not contain the same sample/seed pairs as reference")

    result = {"protocol": {
        "split": "val", "broken_edge_factor": args.factor,
        "definition": "min(component_size, N-component_size)/N",
        "paired_primary_metric": "severed_mass_burden",
        "bootstrap_unit": "patient", "bootstrap_replicates": args.bootstrap,
        "archives": {label: {"path": str(path), "sha256": sha256(path)}
                     for label, path in arms.items()}},
        "summary": {}, "paired_vs_reference": {}}
    for vessel in ("all", "LCA", "RCA"):
        result["summary"][vessel] = {
            label: arm_summary(rows, vessel) for label, rows in rows_by_arm.items()}
        reference_values = patient_values(
            rows_by_arm[args.reference], "severed_mass_burden", vessel)
        result["paired_vs_reference"][vessel] = {}
        for label, rows in rows_by_arm.items():
            if label == args.reference:
                continue
            result["paired_vs_reference"][vessel][label] = bootstrap_delta(
                reference_values, patient_values(rows, "severed_mass_burden", vessel),
                args.bootstrap)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [row for rows in rows_by_arm.values() for row in rows]
    with (args.out_dir / "severed_mass_per_realization.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader(); writer.writerows(all_rows)
    (args.out_dir / "severed_mass_report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))
    print(json.dumps(result["paired_vs_reference"], indent=2))
    print(f"wrote {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
