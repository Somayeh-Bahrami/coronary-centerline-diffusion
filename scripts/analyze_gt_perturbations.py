"""Controlled ground-truth perturbations: Chamfer-versus-connectivity sanity checks.

Starting from the ground-truth centerlines stored in a prediction archive, this
script builds two kinds of synthetic "predictions" and scores them:

  1) Gaussian jitter of every node (sigma = 1, 2, 4 mm by default): moves
     points a little everywhere.
  2) Central-edge breaks (1, 2, 3 edges by default): the most central tree
     edges (largest severed mass) are stretched to 6x their length by rigidly
     moving whole sub-trees; every other edge keeps its exact length.

It reports Chamfer distance, broken-edge fraction, and largest connected
component (LCC) fraction for each condition, to show that point-set and
connectivity metrics can move independently.

Input: an archive from ddim_eval.py --save-pred (only its gt__ and edges__
entries are used). TEST is never accessed. CPU-only.

Usage:
    python scripts/analyze_gt_perturbations.py --self-test
    python scripts/analyze_gt_perturbations.py --pred /path/to/dfs_val_predictions.npz

Outputs (default folder: analyze_gt_perturbations_output/):
    gt_perturbation_per_realization.csv, gt_perturbation_report.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


DEFAULT_SEEDS = (104729, 130363, 155921, 181081, 205019)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def patient_and_vessel(sample: str):
    patient, sep, vessel = sample.rpartition("_")
    if not sep or vessel not in {"LCA", "RCA"}:
        raise ValueError(f"invalid sample id: {sample}")
    return patient, vessel


def edge_severed_mass(n_nodes: int, edges):
    edges = np.asarray(edges, dtype=np.int64)
    adjacency = [[] for _ in range(n_nodes)]
    for index, (left, right) in enumerate(edges):
        adjacency[int(left)].append((int(right), index))
        adjacency[int(right)].append((int(left), index))
    parent = np.full(n_nodes, -2, dtype=np.int64)
    parent_edge = np.full(n_nodes, -1, dtype=np.int64)
    parent[0] = -1
    order, stack = [], [0]
    while stack:
        node = stack.pop(); order.append(node)
        for other, edge_index in adjacency[node]:
            if other == parent[node]:
                continue
            if parent[other] != -2:
                raise ValueError("edges contain a cycle")
            parent[other], parent_edge[other] = node, edge_index
            stack.append(other)
    if len(order) != n_nodes or len(edges) != n_nodes - 1:
        raise ValueError("edges are not one tree")
    subtree = np.ones(n_nodes, dtype=np.int64)
    for node in reversed(order[1:]):
        subtree[parent[node]] += subtree[node]
    mass = np.empty(len(edges), dtype=np.float64)
    for node in order[1:]:
        mass[parent_edge[node]] = min(subtree[node], n_nodes - subtree[node]) / n_nodes
    return mass


def largest_component_fraction(n_nodes: int, edges, keep):
    parent = np.arange(n_nodes, dtype=np.int64)
    size = np.ones(n_nodes, dtype=np.int64)

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for (left, right), retained in zip(edges, keep):
        if not retained:
            continue
        left, right = find(int(left)), find(int(right))
        if left == right:
            continue
        if size[left] < size[right]:
            left, right = right, left
        parent[right] = left
        size[left] += size[right]
    return float(max(size[index] for index in range(n_nodes) if find(index) == index) / n_nodes)


def metrics(pred_xyz, gt_xyz, edges, factor=5.0):
    pred_xyz, gt_xyz = np.asarray(pred_xyz), np.asarray(gt_xyz)
    edges = np.asarray(edges, dtype=np.int64)
    pred_to_gt = cKDTree(gt_xyz).query(pred_xyz, k=1)[0].mean()
    gt_to_pred = cKDTree(pred_xyz).query(gt_xyz, k=1)[0].mean()
    pred_length = np.linalg.norm(pred_xyz[edges[:, 0]] - pred_xyz[edges[:, 1]], axis=1)
    gt_length = np.linalg.norm(gt_xyz[edges[:, 0]] - gt_xyz[edges[:, 1]], axis=1)
    broken = pred_length > factor * gt_length
    return {
        "chamfer_mm": float(pred_to_gt + gt_to_pred),
        "broken_edge_fraction": float(broken.mean()),
        "lcc_fraction": largest_component_fraction(len(gt_xyz), edges, ~broken),
        "n_broken": int(broken.sum()),
        "n_edges": len(edges),
    }


def stable_rng(sample: str, seed: int):
    digest = hashlib.sha256(f"{sample}:{seed}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def central_edge_perturbation(gt_xyz, edges, count, stretch=6.0):
    """Rigidly translate quotient-tree components so selected edges become stretch*GT."""
    gt_xyz = np.asarray(gt_xyz, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    mass = edge_severed_mass(len(gt_xyz), edges)
    ranked = sorted(range(len(edges)), key=lambda i: (
        -mass[i], min(map(int, edges[i])), max(map(int, edges[i]))))
    selected = set(ranked[:count])

    adjacency = [[] for _ in range(len(gt_xyz))]
    for edge_index, (left, right) in enumerate(edges):
        if edge_index not in selected:
            adjacency[int(left)].append(int(right)); adjacency[int(right)].append(int(left))
    component = np.full(len(gt_xyz), -1, dtype=np.int64)
    component_count = 0
    for start in range(len(gt_xyz)):
        if component[start] >= 0:
            continue
        component[start] = component_count
        stack = [start]
        while stack:
            node = stack.pop()
            for other in adjacency[node]:
                if component[other] < 0:
                    component[other] = component_count; stack.append(other)
        component_count += 1
    if component_count != count + 1:
        raise AssertionError("selected tree edges did not create k+1 components")

    quotient = [[] for _ in range(component_count)]
    for edge_index in selected:
        left, right = map(int, edges[edge_index])
        a, b = int(component[left]), int(component[right])
        quotient[a].append((b, left, right))
        quotient[b].append((a, right, left))
    translations = np.zeros((component_count, 3), dtype=np.float64)
    visited = {int(component[0])}
    stack = [int(component[0])]
    while stack:
        current = stack.pop()
        for other, current_node, other_node in quotient[current]:
            if other in visited:
                continue
            vector = gt_xyz[other_node] - gt_xyz[current_node]
            translations[other] = translations[current] + (stretch - 1.0) * vector
            visited.add(other); stack.append(other)
    pred = gt_xyz + translations[component]

    original = np.linalg.norm(gt_xyz[edges[:, 0]] - gt_xyz[edges[:, 1]], axis=1)
    changed = np.linalg.norm(pred[edges[:, 0]] - pred[edges[:, 1]], axis=1)
    selected_mask = np.asarray([index in selected for index in range(len(edges))])
    if not np.allclose(changed[selected_mask], stretch * original[selected_mask], rtol=1e-6):
        raise AssertionError("selected edges did not receive the requested stretch")
    if not np.allclose(changed[~selected_mask], original[~selected_mask], rtol=1e-6):
        raise AssertionError("a non-selected edge changed length")
    return pred, sorted(selected), mass


def patient_values(rows, condition, vessel, metric):
    grouped = {}
    for row in rows:
        if row["condition"] != condition or (vessel != "all" and row["vessel"] != vessel):
            continue
        grouped.setdefault(row["patient"], []).append(float(row[metric]))
    return {patient: float(np.mean(values)) for patient, values in grouped.items()}


def mean_ci(values, n_bootstrap, seed):
    array = np.asarray(list(values.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = array[rng.integers(0, len(array), size=(n_bootstrap, len(array)))].mean(axis=1)
    return {"n_patients": len(array), "mean": float(array.mean()),
            "bootstrap_ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}


def self_test():
    edges = np.asarray([[0, 1], [1, 2], [2, 3]])
    gt = np.asarray([[0., 0, 0], [1., 0, 0], [2., 0, 0], [3., 0, 0]])
    assert metrics(gt, gt, edges)["chamfer_mm"] == 0
    pred, selected, _ = central_edge_perturbation(gt, edges, 1)
    result = metrics(pred, gt, edges)
    assert selected == [1] and result["n_broken"] == 1 and result["lcc_fraction"] == 0.5
    pred, selected, _ = central_edge_perturbation(gt, edges, 2)
    result = metrics(pred, gt, edges)
    assert len(selected) == 2 and result["n_broken"] == 2 and result["lcc_fraction"] == 0.5
    print("self-tests passed")


def main():
    parser = argparse.ArgumentParser(description="Controlled GT perturbation analysis.")
    parser.add_argument("--pred", type=Path,
                        help="archive from ddim_eval.py --save-pred (gt__/edges__ entries)")
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)),
                        help="comma-separated seeds for the Gaussian jitter")
    parser.add_argument("--sigmas", default="1,2,4",
                        help="comma-separated Gaussian jitter sigmas in mm")
    parser.add_argument("--central-counts", default="1,2,3",
                        help="comma-separated numbers of central edges to break")
    parser.add_argument("--factor", type=float, default=5.0,
                        help="broken-edge threshold as a multiple of GT edge length")
    parser.add_argument("--bootstrap", type=int, default=10_000,
                        help="patient-level bootstrap replicates")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(f"{Path(__file__).stem}_output"),
                        help="output folder (default: analyze_gt_perturbations_output)")
    parser.add_argument("--self-test", action="store_true",
                        help="run built-in checks on a small hand-made tree")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        if args.pred is None:
            return
    if args.pred is None:
        parser.error("--pred is required")
    seeds = tuple(int(x) for x in args.seeds.split(","))
    sigmas = tuple(float(x) for x in args.sigmas.split(","))
    central_counts = tuple(int(x) for x in args.central_counts.split(","))

    rows = []
    with np.load(args.pred, allow_pickle=False) as archive:
        samples = sorted(key.split("__", 1)[1] for key in archive.files if key.startswith("gt__"))
        for sample_index, sample in enumerate(samples, start=1):
            gt = np.asarray(archive[f"gt__{sample}"])[:, :3]
            edges = np.asarray(archive[f"edges__{sample}"], dtype=np.int64)
            patient, vessel = patient_and_vessel(sample)
            clean = metrics(gt, gt, edges, args.factor)
            rows.append({"condition": "clean_gt", "sample": sample, "patient": patient,
                         "vessel": vessel, "seed": -1, **clean})
            for sigma in sigmas:
                for seed in seeds:
                    pred = gt + stable_rng(sample, seed).normal(0.0, sigma, size=gt.shape)
                    value = metrics(pred, gt, edges, args.factor)
                    rows.append({"condition": f"gaussian_sigma_{sigma:g}mm", "sample": sample,
                                 "patient": patient, "vessel": vessel, "seed": seed, **value})
            for count in central_counts:
                pred, selected, mass = central_edge_perturbation(gt, edges, count)
                value = metrics(pred, gt, edges, args.factor)
                rows.append({"condition": f"central_{count}_edges", "sample": sample,
                             "patient": patient, "vessel": vessel, "seed": -1,
                             "selected_mean_severed_mass": float(mass[selected].mean()), **value})
            if sample_index % 25 == 0 or sample_index == len(samples):
                print(f"processed {sample_index}/{len(samples)}", flush=True)

    conditions = ["clean_gt"] + [f"gaussian_sigma_{x:g}mm" for x in sigmas] + [
        f"central_{x}_edges" for x in central_counts]
    report = {"protocol": {
        "split": "val", "source_prediction_archive": str(args.pred.resolve()),
        "source_sha256": sha256(args.pred), "gaussian_seeds": seeds,
        "gaussian_sigmas_mm": sigmas, "central_edge_counts": central_counts,
        "central_edge_ranking": "descending min(component_size,N-component_size)/N",
        "central_perturbation": "rigid quotient-component translations; selected edges stretched to 6x GT",
        "broken_edge_factor": args.factor, "chamfer": "bidirectional Euclidean unsquared sum",
        "bootstrap_unit": "patient", "bootstrap_replicates": args.bootstrap,
    }, "summary": {}}
    for vessel in ("all", "LCA", "RCA"):
        report["summary"][vessel] = {}
        for condition in conditions:
            report["summary"][vessel][condition] = {
                metric: mean_ci(patient_values(rows, condition, vessel, metric), args.bootstrap, 20260924)
                for metric in ("chamfer_mm", "broken_edge_fraction", "lcc_fraction")
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with (args.out_dir / "gt_perturbation_per_realization.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)
    (args.out_dir / "gt_perturbation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("condition             Chamfer(mm)   broken      LCC")
    for condition in conditions:
        values = report["summary"]["all"][condition]
        print(f"{condition:22s} {values['chamfer_mm']['mean']:10.3f}  "
              f"{values['broken_edge_fraction']['mean']:7.3f}  {values['lcc_fraction']['mean']:7.3f}")
    print(f"wrote {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
