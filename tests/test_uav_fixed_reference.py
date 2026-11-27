import ast
import copy
import math
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from tools.data_converter.uavdataset_converter import (
    camera_to_reference_transform, convert_annotations, reference_from_raw_lidar,
    world_reference_transform,
)
from tools.plan_uav_geometry import native_depth, window_candidates, write_config
from tools.rebalance_uav_splits import SplitPlan, summarize


ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "configs/uavdataset/det/transfusion/secfpn/camera+lidar/swint_v0p1/v3"


class Array(np.ndarray):
    """Small tensor shim for executing the real range-filter code without torch."""
    def new_tensor(self, value): return array(value)
    def clone(self): return self.copy()
    def all(self, dim=None, **kwargs): return array(np.asarray(self).all(axis=dim, **kwargs))
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return np.asarray(self)
    def exp(self): return array(np.exp(np.asarray(self)))
    def permute(self, *axes): return self.transpose(axes)
    def max(self, dim, keepdims=False):
        return SimpleNamespace(indices=array(np.asarray(self).argmax(axis=dim)),
                               values=array(np.asarray(self).max(axis=dim, keepdims=keepdims)))
    @property
    def device(self): return "cpu"


def array(value):
    return np.asarray(value).view(Array)


def load_class(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class FixedReferenceTest(unittest.TestCase):
    def test_physical_tilt_projection_ground_independence_and_history(self):
        previous = None
        for altitude, pitch in ((34.0, -.035), (36.0, .035)):
            c, s = math.cos(pitch), math.sin(pitch)
            world = np.eye(4)
            world[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
            world[2, 3] = 3 + altitude
            pose = dict(T_world_lidar=world.tolist(), T_world_camera=world.tolist(), base_yaw_deg=0,
                        road_z_m=3, altitude_above_road_m=altitude)
            ref = world_reference_transform(pose, 0, 35)
            raw_transform = reference_from_raw_lidar(pose, ref)
            target = np.array([4., 2., 4.5, 1.])
            raw = np.linalg.inv(world) @ target
            point = raw_transform @ raw
            np.testing.assert_allclose(point[:3], [4, -2, 36.5-altitude])
            changed = dict(pose, road_z_m=500, altitude_above_road_m=999)
            np.testing.assert_allclose(ref, world_reference_transform(changed, 0, 35))
            calibration = dict(T_camera_cv_from_camera_ue=np.eye(4))
            camera = camera_to_reference_transform(pose, calibration, ref)
            np.testing.assert_allclose(np.linalg.inv(camera) @ point, raw, atol=1e-10)
            label = {"objects": [dict(**{"class": "car"}, num_lidar_points=20,
                     bbox3d=dict(size_xyz_m=[4, 2, 2], lidar=dict(center_xyz_m=raw[:3].tolist(),
                     orientation_matrix=world[:3, :3].T.tolist())))]}
            ann, _ = convert_annotations(label, 0, 0, ref, {}, .5, raw_transform)
            np.testing.assert_allclose(ann["gt_boxes"][0, :3], point[:3])
            np.testing.assert_allclose(ann["gt_z_bounds"][0], [point[2]-1, point[2]+1])
            if previous:
                old_ref, old_point = previous
                np.testing.assert_allclose(np.linalg.inv(ref) @ old_ref @ old_point, point)
            previous = ref, point

    def test_depth_offset_and_impossible_windows(self):
        self.assertEqual(native_depth(130), 7)
        rows = window_candidates([-46.30584, -21.49309], [[-47, -45], [-23, -20]], .5)
        self.assertTrue(rows[0]["feasible"])
        self.assertAlmostEqual(rows[0]["reference_offset_m"], 33.899465)
        self.assertTrue(all(not r["feasible"] for r in rows[1:]))
        for row in rows:
            self.assertEqual(native_depth(row["z_voxels"]), row["depth"])
        self.assertFalse(window_candidates([-60, -10], [[-61, -59], [-11, -9]], .5)[0]["feasible"])
        with self.assertRaises(ValueError):
            window_candidates([], [], .5)

    def test_center_filters_keep_same_gt_and_prediction(self):
        namespace = dict(np=np)
        Filter = load_class(ROOT / "mmdet3d/datasets/pipelines/uav_transforms.py", "UAVObjectRangeFilter3D", namespace)
        class Boxes:
            def __init__(self, centers): self.gravity_center = array(centers)
            def __getitem__(self, mask): return Boxes(self.gravity_center[mask])
            def limit_yaw(self, **kwargs): pass
        roi = [-1, -1, -13, 1, 1, 13]
        data = dict(gt_bboxes_3d=Boxes([[0, 0, -12], [0, 0, 13]]), gt_labels_3d=np.array([0, 1]))
        np.testing.assert_array_equal(Filter(roi)(data)["gt_labels_3d"], [0])
        torch = SimpleNamespace(tensor=lambda x, **kw: array(x),
                                cat=lambda xs, dim: array(np.concatenate(xs, axis=dim)),
                                atan2=lambda x, y: array(np.arctan2(x, y)))
        Coder = load_class(ROOT / "mmdet3d/core/bbox/coders/transfusion_bbox_coder.py",
                           "TransFusionBBoxCoder", dict(torch=torch, BaseBBoxCoder=object))
        def decode(origin):
            coder = Coder([0, 0], 1, [1, 1], roi, range_filter_origin=origin)
            return coder.decode(array([[[1., 1.]]]), array([[[0., 0.], [1., 1.]]]),
                                array([[[0., 0.], [0., 0.], np.log([4., 2.])]]),
                                array([[[0., 0.], [0., 0.]]]), array([[[-12., 13.]]]), None, filter=True)[0]["bboxes"]
        self.assertEqual(decode("gravity_center")[0, 2], -14)
        self.assertEqual(decode("bottom_center")[0, 2], 12)

    def test_road_height_groups_and_template_guard(self):
        info = dict(scene_name="A", gt_boxes=[[0, 0, 1, 2, 4, 2, 0], [0, 0, 2, 2, 4, 2, 0]],
                    gt_road_z=[-6, 1], gt_names=["car", "bus"], valid_flag=[True, True], num_lidar_pts=[20, 20])
        report = summarize([info], -5, 5)
        self.assertEqual(report["low_z_count"], 1)
        self.assertEqual(report["span_ge5_frames"], 1)
        plan = SplitPlan(yaml.safe_load((ROOT / "configs/uavdataset/splits/town_v3_rerecord.yaml").read_text()))
        self.assertEqual(plan.spatial_maps["Town04_Opt"]["default_split"], "test")
        with self.assertRaises(ValueError):
            SplitPlan(yaml.safe_load((ROOT / "configs/uavdataset/splits/spatial_v3_rerecord.example.yaml").read_text()))

    def test_recursive_configs_share_audited_geometry(self):
        # Verify the project's parent/default.yaml convention without importing mmcv.
        class ConfigDict(dict):
            def __getattr__(self, key):
                if key not in self: raise AttributeError(key)
                return self[key]
        def attributes(value):
            if isinstance(value, dict): return ConfigDict({k: attributes(v) for k, v in value.items()})
            if isinstance(value, list): return [attributes(v) for v in value]
            return value
        def merge(dest, src):
            for key, value in src.items():
                if isinstance(value, dict) and isinstance(dest.get(key), dict): merge(dest[key], value)
                else: dest[key] = copy.deepcopy(value)
        experiment_paths = sorted(path for path in V3.glob("*/*.yaml") if path.name != "default.yaml")
        self.assertEqual(len(experiment_paths), 9)
        for path in experiment_paths:
            config = {}
            for parent in reversed(path.parent.parents):
                default = parent / "default.yaml"
                if default.is_file(): merge(config, yaml.safe_load(default.read_text()) or {})
            merge(config, yaml.safe_load((path.parent / "default.yaml").read_text()))
            merge(config, yaml.safe_load(path.read_text()))
            config["reference_offset_m"] = 35.0
            config = runpy.run_path(str(ROOT / "mmdet3d/utils/config.py"))["recursive_eval"](attributes(config))
            self.assertEqual(config["max_sweeps"], 9)
            self.assertEqual(config["voxel_size"], [.1, .1, .2])
            self.assertEqual(config["reference_mode"], "fixed_offset")
            self.assertEqual(config["evaluation"]["save_best"], "uav/3D_mAP@0.50")
            channels = config["model"]["fuser"]["in_channels"][1]
            backbone = config["model"]["encoders"]["lidar"]["backbone"]
            pool = backbone["vertical_pool_size"]
            vertical_convs = backbone.get("vertical_conv_downsample", False)
            self.assertEqual(vertical_convs, path == V3 / "town/d2-conv-keepfuser-s9-e20.yaml")
            if vertical_convs:
                self.assertIsNone(pool)
                self.assertEqual(backbone["expected_native_depth"], 7)
                self.assertEqual(config["load_from"], "pretrained/bevfusion-uav-v3-keepfuser.pth")
                self.assertIsNone(config["resume_from"])
            self.assertEqual(channels, 256 if pool is not None or vertical_convs else 896)
            self.assertEqual(backbone["sparse_shape"], [1024, 1024, 131])
            self.assertEqual(config["model"]["encoders"]["camera"]["vtransform"]["zbound"], [-13, 13, 26])
            self.assertIn("_" + config["split_protocol"] + "_s9.pkl", config["data"]["train"]["ann_file"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "default.yaml"
            path.write_text((V3 / "default.yaml").read_text())
            candidate = window_candidates([-46, -21], [[-47, -45], [-22, -20]], .5)[0]
            write_config(path, candidate)
            config = yaml.safe_load(path.read_text())
            self.assertEqual(config["reference_offset_m"], 33.5)
            self.assertEqual(native_depth(config["grid_size"][2]-1), 7)


if __name__ == "__main__":
    unittest.main()
