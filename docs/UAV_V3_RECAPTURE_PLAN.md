# V3 重录与训练指南

固定体素 `[0.1,0.1,0.2]` m、S9，检测原点在 LiDAR 下方固定 C 米。

## 1. 录制（在录制工程执行）

修改 `configs/UAVdataset.yaml` 原有 `uav.altitude`：

```yaml
min_above_road_m: 34.0
max_above_road_m: 36.0
```

保留原扰动配置，晴天完整录制：

```bash
python scripts/collect_all_routes.py --weather clear --run-id run_0001 --disturbance --num-frames -1 --output-root dataset_v3
```

保留全部 RGB、LiDAR、labels、pose 以及 run 根目录的 JSON/YAML。输出 run 必须为空。

## 2. 统计并确定 C（以下在工作机 BEVFusion 根目录、原训练环境执行）

```bash
RAW=data/dataset_v3
DATA=data/uavdataset_v3
CFG=configs/uavdataset/det/transfusion/secfpn/camera+lidar/swint_v0p1/v3
python tools/plan_uav_geometry.py --root-path "$RAW" --out-dir runs/v3_geometry --write-config "$CFG/default.yaml"
```

扫描全部原始帧；结果为 `runs/v3_geometry/geometry_audit.json` 和 `scene_profiles.csv`。
程序输出 D=7～3 的范围、偏移、越界数量；D=7 可行时，自动写入公共配置，之后两套划分共用。
**若提示 D7 不可行，先查看报告，不继续转换，也不通过删框强行满足。** 重跑时换一个新的 `--out-dir`。

偏移规则：在真实姿态重力对齐后，GT 中心 Z 包络为 `[a,b]`，则对称窗口的 `C=−(a+b)/2`。
各 D 共用这个 C；D 改变的是窗口厚度，不是偏移量。默认上下规划余量各 0.5 m，不保证随机训练增强下零越界。

| D | 常用 Z 厚度 | 此 D 允许的最大厚度 |
|---:|---:|---:|
| 7 | 26.0 m | 27.0 m |
| 6 | 22.8 m | 23.8 m |
| 5 | 19.6 m | 20.6 m |
| 4 | 16.4 m | 17.4 m |
| 3 | 13.2 m | 14.2 m |

厚度按 0.2 m 对齐；程序在必要时增加厚度，但保持 D 不变。若 `b−a+2×余量` 超过允许厚度，此 D 无法全量覆盖。
物理扰动已通过实际位姿和新观测计入。

## 3. 转换数据

```bash
python tools/create_uavdataset.py --root-path "$RAW" --out-dir "$DATA" --split-file configs/uavdataset/splits/town_v3_rerecord.yaml --reference-config "$CFG/default.yaml" --keyframe-stride 5 --max-sweeps 9 --image-mode reference --visualize-samples 6
```

`reference` 模式仍需保留原始 RGB。重新写同一输出时才加 `--overwrite`。

## 4. 生成整地图划分并执行完整审计

```bash
python tools/rebalance_uav_splits.py --dataset-root "$DATA" --plan configs/uavdataset/splits/town_v3_rerecord.yaml --output-dir "$DATA" --output-pattern 'uavdataset_infos_{split}_town_s{sweeps}.pkl' --sweeps 9 --audit-name town_split_audit
python tools/analyze_uav_dataset.py "$CFG/town/d7-s9-e20.yaml" --raw-root "$RAW" --converted-root "$DATA" --source-pattern 'uavdataset_infos_{split}_town_s9.pkl' --sweeps 9 --train-augment-repeats 2 --run-name v3_town_final
```

核查框与点云投影、训练增强后 GT 越界、S9 点云支撑和体素容量。固定偏移模式不会自动建议扩大 Z 范围；不要盲目覆盖审计配置。

## 5. 第二份空间划分（本地审阅已经完成，2026-11-16）

这一步由 Codex 读取工作机复制的统计与 PKL，分析后编写划分 YAML；原脚本不自动寻找均衡空间区域，不需要你自己计算坐标。
已根据 `result/data/uavdataset_v3` 的新 PKL 生成候选 `configs/uavdataset/splits/spatial_v3_rerecord.yaml`。
**先把这个 YAML 同步到工作机同一路径。无需重录、重算 C 或重新转换点云。** 保留工作机第 2 步已经写好的公共几何配置。

这份候选保留 train/val/test = **2590/1876/1567** 帧，排除 604 帧；GT 高度跨度 ≥5 m 候选帧为 **51/15/40**。它改善覆盖，但验证集没有道路参考 Z < −5 m 目标，不能称为强高差均衡。详见 [本次审阅](UAV_V3_STEP5_REVIEW.md)。

在工作机预览：

```bash
python tools/rebalance_uav_splits.py --dataset-root "$DATA" --plan configs/uavdataset/splits/spatial_v3_rerecord.yaml --output-dir "$DATA" --output-pattern 'uavdataset_infos_{split}_spatial_s{sweeps}.pkl' --sweeps 9 --audit-name spatial_split_audit --dry-run
```

数量与上面一致、`short_sweep_dropped_total=0`、`cross_split_sweeps_removed=0` 后正式生成并审计：

```bash
python tools/rebalance_uav_splits.py --dataset-root "$DATA" --plan configs/uavdataset/splits/spatial_v3_rerecord.yaml --output-dir "$DATA" --output-pattern 'uavdataset_infos_{split}_spatial_s{sweeps}.pkl' --sweeps 9 --audit-name spatial_split_audit
python tools/analyze_uav_dataset.py "$CFG/spatial/d7-s9-e20.yaml" --raw-root "$RAW" --converted-root "$DATA" --source-pattern 'uavdataset_infos_{split}_spatial_s9.pkl' --sweeps 9 --train-augment-repeats 2 --run-name v3_spatial_final
```

完成后复制工作机 `runs/v3_town_final/analysis.json`、`recommended_changes.yaml` 和 `runs/v3_spatial_final/analysis.json`、`recommended_changes.yaml` 回本项目 `result/runs/`，分别保留两个 run 文件夹，供检查训练增强和点云支撑。当前 result 中的 `uav_v3_sensor_*` 是旧版本报告，不能替代这四个文件。

## 6. 准备权重并训练

```bash
python tools/filter_uav_pretrained.py pretrained/bevfusion-det.pth pretrained/bevfusion-uav-v3-keepfuser.pth
python tools/filter_uav_pretrained.py pretrained/bevfusion-det.pth pretrained/bevfusion-uav-v3-initfuser.pth --drop-fuser
P=town
torchpack dist-run -np 1 python tools/train.py "$CFG/$P/d7-s9-e20.yaml" --run-dir "runs/uav-v3-$P-d7-s9-e20"
torchpack dist-run -np 1 python tools/train.py "$CFG/$P/d2-keepfuser-s9-e20.yaml" --run-dir "runs/uav-v3-$P-d2-keepfuser-s9-e20"
torchpack dist-run -np 1 python tools/train.py "$CFG/$P/d2-initfuser-s9-e20.yaml" --run-dir "runs/uav-v3-$P-d2-initfuser-s9-e20"
```

把本次 D=7 的验证集最优 checkpoint 复制为 `runs/uav-v3-town-d7-s9-e20/selected.pth`，再微调：

```bash
torchpack dist-run -np 1 python tools/train.py "$CFG/$P/d7-ft-s9-e6.yaml" --run-dir "runs/uav-v3-$P-d7-ft-s9-e6"
```

空间划分审计通过后设 `P=spatial`，重复四组训练；微调使用它自己的 `selected.pth`，不能跨划分加载 UAV checkpoint。
验证集用于选择权重，最终固定后测试；评估命令如下，替换 checkpoint 路径：

```bash
python tools/evaluate.py "runs/uav-v3-$P-d7-s9-e20/configs.yaml" <checkpoint路径> --split test
```

改动摘要见 [UAV_V3_CHANGES.md](UAV_V3_CHANGES.md)。
