"""Pinned remote build and Modal resources."""

from shlex import quote
import modal

from lab import ROOT

app = modal.App("b200-kernel-lab")
attention_app = modal.App("b200-kernel-lab-attention")
profile_app = modal.App("b200-kernel-lab-profile")
gemm_profile_app = modal.App("b200-kernel-lab-gemm-profile")
CUTLASS_REV = "db1c288993354c88e551c40c19a8fb93a774a241"
CUTLASS_DOWNLOAD = quote(
    "from urllib.request import urlretrieve; "
    f"urlretrieve('https://codeload.github.com/NVIDIA/cutlass/tar.gz/{CUTLASS_REV}', '/tmp/cutlass.tar.gz')"
)
volume = modal.Volume.from_name("b200-kernel-lab", create_if_missing=True)
def cuda_image(version):
    return (
        modal.Image.from_registry(f"nvidia/cuda:{version}-devel-ubuntu24.04", add_python="3.12")
        .workdir("/workspace")
        .pip_install(
            "torch==2.9.1",
            "nvidia-cutlass-dsl[cu13]==4.8.1",
            "cuda-bindings==13.5.0",
            "numpy==2.2.6",
        )
    )


base = cuda_image("13.1.1")
gemm_base = (
    base.add_local_file(
        ROOT / "baselines/cublaslt.cpp", "/opt/lab/cublaslt.cpp", copy=True
    )
    .run_commands(
        "nvcc -O2 -shared -Xcompiler=-fPIC /opt/lab/cublaslt.cpp -lcublasLt -o /opt/lab/libcublaslt_lab.so"
    )
    .run_commands(
        f"mkdir -p /opt/lab/cutlass && python -c {CUTLASS_DOWNLOAD} "
        "&& tar -xzf /tmp/cutlass.tar.gz -C /opt/lab/cutlass --strip-components=1 "
        "&& rm /tmp/cutlass.tar.gz"
    )
    .add_local_file(
        ROOT / "baselines/cutlass_mxfp4.cu", "/opt/lab/cutlass_mxfp4.cu", copy=True
    )
    .run_commands(
        "nvcc -std=c++17 -O3 -arch=sm_100a --expt-relaxed-constexpr -shared -Xcompiler=-fPIC "
        "-I/opt/lab/cutlass/include -I/opt/lab/cutlass/tools/util/include "
        "/opt/lab/cutlass_mxfp4.cu -o /opt/lab/libcutlass_mxfp4.so",
        "nm -D --defined-only /opt/lab/libcutlass_mxfp4.so | grep ' T cutlass_mx_create$'",
    )
)
sources = ("lab", "kernels", "baselines", "modal_runner", "integration")
image = gemm_base.add_local_python_source(*sources)
grouped_app = modal.App("b200-kernel-lab-grouped")
grouped_base = gemm_base.pip_install("flashinfer-python==0.7.5.post1").run_commands(
    "python -m pip install --no-deps nvidia-cudnn-frontend==1.35.1 nvidia-cudnn-cu12==9.29.0.40"
)
# The SM100 Cake NVFP4 kernels require the CUDA 13.4 PTX assembler.
attention_image = cuda_image("13.4.3").pip_install(
    "flashinfer-python==0.7.5.post1",
    "flash-attn-4[cu13]==4.0.0b40",
).add_local_python_source("lab", "kernels", "baselines", "modal_runner", "integration")
gpu = dict(
    image=image, gpu="B200", timeout=900, scaledown_window=2, volumes={"/data": volume}
)

profile_image = base.add_local_python_source(
    "lab", "kernels", "baselines", "modal_runner", "integration"
)

grouped_image = (
    grouped_base.add_local_file(
        ROOT / "baselines/cutlass_grouped.cu", "/opt/lab/cutlass_grouped.cu", copy=True
    ).run_commands(
        "nvcc -std=c++17 -O3 -arch=sm_100a --expt-relaxed-constexpr -shared -Xcompiler=-fPIC "
        "-I/opt/lab/cutlass/include -I/opt/lab/cutlass/tools/util/include "
        "/opt/lab/cutlass_grouped.cu -o /opt/lab/libgrouped.so",
        "for symbol in grouped_create grouped_run grouped_error grouped_destroy; do "
        "nm -D --defined-only /opt/lab/libgrouped.so | grep \" T $symbol$\" || exit 1; done",
    ).add_local_python_source(*sources)
)
