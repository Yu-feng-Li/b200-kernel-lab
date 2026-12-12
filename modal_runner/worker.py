"""Plugin loading, input preparation, validation and reproducible snapshots."""
import ctypes
import importlib.util
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from lab import save_json
from lab.errors import ValidationFailure


def load_kernel(folder):
    spec = importlib.util.spec_from_file_location(
        "kernel_under_test", folder / "kernel.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


def prepare(op, case, reference=True, compact=False):
    if op == "gemm":
        from kernels.common.inputs import gemm_inputs, grouped_inputs

        if "M_list" in case:
            import torch

            x = grouped_inputs(case)
            ref = torch.cat([g.a_bf16.float() @ g.b_bf16.float().T for g in x.experts]) if reference else None
            return x, ref

        x = gemm_inputs(case, compact=compact)
        ref = x.a_bf16.float() @ x.b_bf16.float().T if reference else None
        return x, ref
    if case["operation"] == "decode_layer":
        from integration.layer_reference import prepare_layer, reference_layer

        x = prepare_layer(case)
        return x, reference_layer(case, x) if reference else None
    from kernels.attention.inputs import (
        prepare as prepare_attention,
    )
    from kernels.attention.inputs import (
        reference as reference_attention,
    )

    x = prepare_attention(case)
    return x, reference_attention(case, x) if reference else None


def verify(output, reference, op, *, atol=None, rtol=0.009, relative_l2=None, metrics=None):
    import torch

    if output.shape != reference.shape:
        raise ValidationFailure(f"输出形状 {output.shape} 与参考 {reference.shape} 不一致")
    output = output.float()
    reference = reference.float()
    error = (output - reference).abs()
    max_error = float(error.max())
    if atol is None:
        atol = 0.025 if op == "gemm" else 0.01
    limit = atol + reference.abs() * rtol
    if not torch.isfinite(error).all():
        raise ValidationFailure("输出出现 NaN 或 Inf")
    if metrics is not None:
        metrics["max_abs_error"] = max_error
        if op == "attn":
            dot = torch.dot(output.flatten(), reference.flatten())
            cosine = dot / (output.norm() * reference.norm()).clamp_min(1e-12)
            metrics["cosine_similarity"] = float(cosine.clamp(-1, 1))
    if relative_l2 is not None or metrics is not None:
        relative_error = float(error.norm() / reference.norm().clamp_min(1e-12))
        if metrics is not None:
            metrics["relative_l2_error"] = relative_error
        if relative_l2 is not None and relative_error > relative_l2:
            raise ValidationFailure(f"精度校验失败，相对 L2 误差 {relative_error:.6g}")
    if (error > limit).any():
        raise ValidationFailure(f"精度校验失败，最大绝对误差 {max_error:.6g}")
    return max_error


def initialize(folder, plan, source):
    folder.mkdir(parents=True)
    save_json(folder / "plan.json", plan)
    if source:
        (folder / "kernel.py").write_bytes(source)
    snapshot = folder / "source"
    snapshot.mkdir()
    modules = ["lab", "kernels", "baselines", "modal_runner"]
    if (Path(__file__).resolve().parents[1] / "integration").is_dir():
        modules.append("integration")
    for name in modules:
        shutil.copytree(
            Path(__file__).resolve().parents[1] / name,
            snapshot / name,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    for cpp in Path("/opt/lab").glob("*.c*"):
        if cpp.suffix not in (".cpp", ".cu"):
            continue
        shutil.copy2(cpp, snapshot / "baselines" / cpp.name)
    (folder / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True))
    packages = {}
    for name in (
        "torch",
        "triton",
        "nvidia-cutlass-dsl",
        "cuda-bindings",
        "flashinfer-python",
        "flash-attn-4",
        "nvidia-cudnn-frontend",
        "nvidia-cudnn-cu12",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    cublaslt = Path("/opt/lab/libcublaslt_lab.so")
    if cublaslt.is_file():
        try:
            runtime_version = ctypes.CDLL(str(cublaslt)).cublasLtGetVersion
            runtime_version.restype = ctypes.c_size_t
            runtime_version.argtypes = []
            packages["cublaslt_version"] = runtime_version()
        except (OSError, AttributeError) as error:
            packages["cublaslt_version_error"] = str(error)
    save_json(folder / "environment.json", packages)


