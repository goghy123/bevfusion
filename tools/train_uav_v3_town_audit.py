"""Run Town training and verify the sparse-convolution variant on its first batch."""

import shlex
import sys
from functools import wraps

import torch
from filter_uav_pretrained import removal_reason
from mmcv.runner import Hook
from train import main

from mmdet3d.apis import train as train_api
from mmdet3d.ops.spconv import SparseConvTensor

VERTICAL_PREFIX = "encoders.lidar.backbone.vertical_convs."
CHECKPOINT = "pretrained/bevfusion-uav-v3-keepfuser.pth"


class TownConvAudit(Hook):
    def __init__(self, runner):
        self.model = runner.model.module
        self.logger = runner.logger
        self.loaded = False
        self.finished = False
        self.shapes = []
        self.handles = []

        original_load = runner.load_checkpoint

        @wraps(original_load)
        def load_checkpoint(filename, *args, **kwargs):
            if str(filename) != CHECKPOINT:
                raise RuntimeError(f"Expected {CHECKPOINT}, got {filename}")
            before = {
                key: value.detach().cpu().clone()
                for key, value in self.model.state_dict().items()
                if key.startswith(VERTICAL_PREFIX)
            }
            checkpoint = original_load(filename, *args, **kwargs)
            self.check_checkpoint(checkpoint, before)
            self.loaded = True
            return checkpoint

        runner.load_checkpoint = load_checkpoint

    def check_checkpoint(self, checkpoint, before):
        source = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in checkpoint.get("state_dict", checkpoint).items()
        }
        current = self.model.state_dict()
        for prefix in ("encoders.camera.", "encoders.lidar.", "fuser."):
            matched = 0
            absent = []
            for key, value in current.items():
                if not key.startswith(prefix) or key.startswith(VERTICAL_PREFIX):
                    continue
                if key not in source and (removal_reason(key) or key.endswith(".num_batches_tracked")):
                    absent.append(key)
                    continue
                if key not in source or not torch.equal(value.detach().cpu(), source[key].cpu().to(dtype=value.dtype)):
                    raise RuntimeError(f"Checkpoint tensor missing or load differs: {key}")
                matched += 1
            if matched == 0:
                raise RuntimeError(f"No checkpoint tensors verified for {prefix}")
            self.logger.info("Town audit checkpoint %s matched=%d allowed_missing=%s", prefix, matched, absent)

        weights = [f"{VERTICAL_PREFIX}{index}.0.weight" for index in (0, 1)]
        if not all(key in before for key in weights) or any(key.startswith(VERTICAL_PREFIX) for key in source):
            raise RuntimeError("Expected both new convolution weights only in the initialized model")
        for key, value in before.items():
            if not torch.equal(value, current[key].detach().cpu()):
                raise RuntimeError(f"Default initialization changed during checkpoint load: {key}")
        self.logger.info("Town audit checkpoint %s default_initialization_preserved=%s", CHECKPOINT, sorted(before))

    def before_run(self, runner):
        if not self.loaded or runner.epoch != 0 or runner.iter != 0:
            raise RuntimeError("Town audit requires a fresh run with the keepfuser checkpoint")
        backbone = self.model.encoders["lidar"]["backbone"]
        if backbone.vertical_convs is None or backbone.vertical_pool_size is not None:
            raise RuntimeError("Town audit requires vertical sparse convolutions with pooling disabled")
        self.original_dense = SparseConvTensor.dense
        self.handles = [
            backbone.conv_out.register_forward_hook(self.sparse_hook("conv_out", 7)),
            backbone.vertical_convs[0][0].register_forward_hook(self.sparse_hook("vertical_conv_1", 4)),
            backbone.vertical_convs[1][0].register_forward_hook(self.sparse_hook("vertical_conv_2", 2)),
            self.model.fuser.register_forward_pre_hook(self.check_fuser_input),
        ]

        def check_dense(sparse, *args, **kwargs):
            return self.check_dense(sparse, *args, **kwargs)

        SparseConvTensor.dense = check_dense
        self.logger.info("Town audit GPU %s", torch.cuda.get_device_name())

    def sparse_hook(self, name, depth):
        def check(module, args, output):
            if not isinstance(output, SparseConvTensor) or not output.features.is_cuda:
                raise RuntimeError(f"{name} did not emit a CUDA SparseConvTensor")
            spatial = tuple(output.spatial_shape)
            features = tuple(output.features.shape)
            self.logger.info("Town audit %s sparse_shape=%s active_features=%s", name, spatial, features)
            if spatial != (128, 128, depth) or features[1] != 128:
                raise RuntimeError(f"Unexpected {name} output: {spatial}, {features}")
            self.shapes.append(depth)

        return check

    def check_dense(self, sparse, *args, **kwargs):
        if self.shapes != [7, 4, 2] or sparse.spatial_shape[-1] != 2:
            raise RuntimeError(f"Premature densification after sparse depths {self.shapes}")
        dense = self.original_dense(sparse, *args, **kwargs)
        shape = tuple(dense.shape)
        self.logger.info("Town audit dense shape=%s", shape)
        if shape != (int(sparse.batch_size), 128, 128, 128, 2):
            raise RuntimeError(f"Unexpected dense tensor shape: {shape}")
        self.shapes.append("dense")
        return dense

    def check_fuser_input(self, module, args):
        camera, lidar = args[0]
        shape = tuple(lidar.shape)
        self.logger.info("Town audit fuser camera=%s lidar=%s", tuple(camera.shape), shape)
        if self.shapes != [7, 4, 2, "dense"] or shape != (camera.shape[0], 256, 128, 128):
            raise RuntimeError(f"Unexpected fuser input: {shape}, after {self.shapes}")
        self.shapes.append("fuser")

    def after_train_iter(self, runner):
        if self.finished:
            return
        self.remove_hooks()
        backbone = self.model.encoders["lidar"]["backbone"]
        valid = self.shapes == [7, 4, 2, "dense", "fuser"]
        for index in (0, 1):
            weight = backbone.vertical_convs[index][0].weight
            grad = weight.grad
            if grad is None:
                self.logger.error("Town audit vertical_conv_%d weight gradient missing", index + 1)
                valid = False
                continue
            finite = bool(torch.isfinite(grad).all().item())
            nonzero = int(torch.count_nonzero(grad).item())
            self.logger.info(
                "Town audit vertical_conv_%d grad_shape=%s finite=%s nonzero=%d/%d l2=%.8g",
                index + 1, tuple(grad.shape), finite, nonzero, grad.numel(), grad.float().norm().item(),
            )
            valid = valid and finite and nonzero > 0
        if not valid:
            raise RuntimeError("Town audit failed on the first training batch")
        self.finished = True
        self.logger.info("Town audit PASS on first training batch; continuing configured training")

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        if self.handles:
            SparseConvTensor.dense = self.original_dense
        self.handles.clear()


if __name__ == "__main__":
    build_runner = train_api.build_runner
    audits = []

    @wraps(build_runner)
    def build_audited_runner(*args, **kwargs):
        runner = build_runner(*args, **kwargs)
        audit = TownConvAudit(runner)
        audits.append(audit)
        runner.register_hook(audit, priority="LOWEST")
        return runner

    print(f"Town audit command: {shlex.join([sys.executable, *sys.argv])}", flush=True)
    train_api.build_runner = build_audited_runner
    try:
        main()
    finally:
        for audit in audits:
            audit.remove_hooks()
