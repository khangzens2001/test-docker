from contextlib import contextmanager
from typing import Iterator
from app.core.config import settings

try:
    from app.core.exceptions import CudaUnavailableError
except ImportError:

    class CudaUnavailableError(RuntimeError):
        """Raised when REQUIRE_CUDA=true and PyTorch/ORT CUDA runtime is unavailable."""


def preload_cuda_runtime() -> bool:
    """Safely preload PyTorch CUDA context and ORT DLLs for GPU inference without raising on CPU-only hosts."""
    try:
        import torch

        if torch.cuda.is_available() and hasattr(torch, "zeros"):
            _ = torch.zeros(1, device="cuda")
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def assert_cuda_ready() -> None:
    """Ensure PyTorch CUDA context is initialized BEFORE importing onnxruntime."""
    if not settings.REQUIRE_CUDA:
        return None

    try:
        import torch

        if torch.cuda.is_available() and hasattr(torch, "zeros"):
            _ = torch.zeros(1, device="cuda")
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
    except Exception as exc:
        raise CudaUnavailableError(
            f"REQUIRE_CUDA=true: CUDA runtime import failed: {exc}"
        ) from exc

    providers = list(ort.get_available_providers())
    torch_ok = bool(torch.cuda.is_available())
    if "CUDAExecutionProvider" not in providers or not torch_ok:
        raise CudaUnavailableError(
            "REQUIRE_CUDA=true: CUDAExecutionProvider and torch.cuda are required "
            f"(torch.cuda.is_available()={torch_ok}, providers={providers})."
        )
    return None


@contextmanager
def cuda_guard() -> Iterator[None]:
    """Context manager ensuring PyTorch CUDA context & cuBLAS/cuDNN DLLs are active before ORT execution."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass
    yield
