"""Plan a fixed-offset UAV frame from every raw label, before converting clouds."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

try:
    from .data_converter.uavdataset_converter import (
        convert_annotations, discover_scenes, inspect_scene_files, load_json,
        reference_from_raw_lidar, world_reference_transform,
    )
except ImportError:
    from data_converter.uavdataset_converter import (
        convert_annotations, discover_scenes, inspect_scene_files, load_json,
        reference_from_raw_lidar, world_reference_transform,
    )


def native_depth(n):
    """Current basicblock SparseEncoder: Z padding 1,1,0, then conv_out."""
    depth = n + 1
    for padding in (1, 1, 0, 0):
        depth = (depth + 2 * padding - 3) // 2 + 1
    return depth


def window_candidates(z, bounds, margin):
    z = np.asarray(z, dtype=float)
    bounds = np.asarray(bounds, dtype=float).reshape(-1, 2)
    if not len(z) or not np.isfinite(z).all() or not np.isfinite(bounds).all():
        raise ValueError("Planning requires finite, non-empty GT in the XY range")
    if len(bounds) != len(z):
        raise ValueError("Center and corner bounds must describe the same GT")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and non-negative")
    # A single global offset serves all D and both split protocols.
    offset = -float(z.min() + z.max()) / 2
    rows = []
    for depth in range(7, 2, -1):
        preferred, maximum = 16 * depth + 18, 16 * depth + 23
        needed = math.ceil((float(np.ptp(z)) + 2 * margin + 1e-5) / 0.2)
        n = min(max(preferred, needed), maximum)
        width = round(n * 0.2, 6)
        low, high = -width / 2, width / 2
        inside = (z + offset > low + margin) & (z + offset < high - margin)
        full = (bounds[:, 0] + offset > low) & (bounds[:, 1] + offset < high)
        interval = [low + margin - float(z.min()), high - margin - float(z.max())]
        rows.append(dict(depth=depth, z_voxels=n, sparse_z=n+1, width_m=width,
                         z_range=[low, high], reference_offset_m=offset,
                         feasible=bool(inside.all()), allowed_offset_interval_m=interval if interval[0] < interval[1] else None,
                         center_outside_margin=int((~inside).sum()),
                         true_box_outside_z=int((~full).sum()), gt_count=len(z),
                         spare_each_side_m=(width-float(np.ptp(z)))/2))
        assert native_depth(n) == depth
    return rows


def audit_raw(root, margin):
    design_z, design_bounds, identities = [], [], []
    all_z, segments, physical = [], {}, []
    class_counts = Counter()
    for run in discover_scenes(root):
        inspected = inspect_scene_files(run, allow_partial=False)
        scene_ids = {}
        if (run / "scenes.json").exists():
            for segment in load_json(run / "scenes.json")["scenes"]:
                for i in range(segment["start_frame"], segment["end_frame_exclusive"]):
                    scene_ids[i] = segment["scene_id"]
        run_key = run.relative_to(root).as_posix()
        print("Scanning", run_key, flush=True)
        for frame in inspected["indices"]:
            pose = load_json(inspected["files"]["pose"][frame])
            reference = world_reference_transform(pose, 0, reference_offset_m=0.0)
            transform = reference_from_raw_lidar(pose, reference)
            ann, counts = convert_annotations(
                load_json(inspected["files"]["labels"][frame]), float(pose["carla_timestamp"]),
                0, reference, {}, 0.5, transform)
            boxes, bounds = ann["gt_boxes"], ann["gt_z_bounds"]
            if not np.isfinite(boxes).all() or not np.isfinite(bounds).all():
                raise ValueError("Non-finite GT: {}/{}".format(run_key, frame))
            all_z.extend(boxes[:, 2].tolist())
            class_counts.update(counts)
            keep = ann["valid_flag"] & (np.abs(boxes[:, 0]) < 51.2) & (np.abs(boxes[:, 1]) < 51.2)
            z = boxes[keep, 2]
            design_z.extend(z.tolist())
            design_bounds.extend(bounds[keep].tolist())
            identities.extend(["{}/{:06d}:{}".format(run_key, frame, name) for name in ann["gt_names"][keep]])
            disturbance = pose.get("attitude_disturbance", {})
            angles = [float(disturbance.get(k+"_deg", 0)) for k in ("roll", "pitch", "yaw")]
            physical.append(angles)
            segment = scene_ids.get(frame, "scene_{:04d}".format(frame // 200))
            key = run_key + "/" + segment
            if key not in segments:
                segments[key] = dict(run_key=run_key, segment=segment, town=inspected["metadata"].get("route_map"),
                                     start_frame=frame, end_frame=frame, frames=0, gt=0, span_ge5_frames=0,
                                     low_road_gt=0, active_disturbance_frames=0, max_span_m=0.0,
                                     xmin=math.inf, xmax=-math.inf, ymin=math.inf, ymax=-math.inf)
            row = segments[key]
            row["frames"] += 1
            row["end_frame"] = frame
            row["gt"] += len(z)
            row["active_disturbance_frames"] += int(disturbance.get("event_index") is not None)
            span = float(np.ptp(z)) if len(z) else 0.0
            row["max_span_m"] = max(row["max_span_m"], span)
            row["span_ge5_frames"] += int(span >= 5)
            road_z = z + float(reference[2, 3]) - float(pose["road_z_m"])
            row["low_road_gt"] += int((road_z < -5).sum())
            for axis, value in zip(("x", "y"), (reference[0, 3], -reference[1, 3])):
                row[axis+"min"] = min(row[axis+"min"], float(value))
                row[axis+"max"] = max(row[axis+"max"], float(value))
    candidates = window_candidates(design_z, design_bounds, margin)
    z, bounds = np.asarray(design_z), np.asarray(design_bounds)
    for row in candidates:
        shifted = z + row["reference_offset_m"]
        outside = (shifted <= row["z_range"][0] + margin) | (shifted >= row["z_range"][1] - margin)
        row["outside_examples"] = np.asarray(identities)[outside][:20].tolist()
    physical = np.asarray(physical)
    return dict(raw_root=str(root.resolve()), frames=len(physical), all_saved_gt=len(all_z),
                classes=dict(class_counts), planning_gt=len(z),
                all_saved_center_z_percentiles=np.percentile(all_z, [0, 1, 50, 99, 100]).tolist(),
                planning_center_z_percentiles=np.percentile(z, [0, 1, 50, 99, 100]).tolist(),
                true_corner_z_range=[float(bounds[:, 0].min()), float(bounds[:, 1].max())],
                margin_m=margin, physical_attitude_min_deg=physical.min(axis=0).tolist(),
                physical_attitude_max_deg=physical.max(axis=0).tolist(),
                planning_basis="all saved valid GT inside XY +/-51.2, all raw frames; dataset construction, not test-score tuning",
                perturbation="physical recording only; exact pose compensation; no pose-estimation noise",
                min_center_gt=identities[int(z.argmin())], max_center_gt=identities[int(z.argmax())],
                candidates=candidates, segments=list(segments.values()))


def write_config(path, candidate):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    width = candidate["width_m"]
    config.update(reference_offset_m=candidate["reference_offset_m"],
                  point_cloud_range=[-51.2, -51.2, -width/2, 51.2, 51.2, width/2],
                  grid_size=[1024, 1024, candidate["sparse_z"]])
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--margin-m", type=float, default=0.5,
                        help="Planning margin, not a guarantee against stochastic train augmentation")
    parser.add_argument("--write-config", type=Path,
                        help="Update the checked-in v3/default.yaml with feasible D7 geometry")
    args = parser.parse_args()
    report = audit_raw(args.root_path, args.margin_m)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "geometry_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out_dir / "scene_profiles.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["segments"][0]))
        writer.writeheader()
        writer.writerows(report["segments"])
    for row in report["candidates"]:
        print("D={depth} W={width_m:.1f}m C={reference_offset_m:.4f}m feasible={feasible} center_out={center_outside_margin} box_out={true_box_outside_z}".format(**row))
    if args.write_config:
        if not report["candidates"][0]["feasible"]:
            raise SystemExit("D7 cannot cover all planning GT at the requested margin. Report saved; config unchanged. Review before converting.")
        write_config(args.write_config, report["candidates"][0])
        print("Updated", args.write_config)


if __name__ == "__main__":
    main()
