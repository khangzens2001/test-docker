from app.core.config import settings
from app.core.cuda_guard import assert_cuda_ready, preload_cuda_runtime


def _preload_torch_cuda_libs() -> None:
    import torch

    if torch.cuda.is_available() and hasattr(torch, "zeros"):
        _ = torch.zeros(1, device="cuda")


try:
    import onnxruntime as ort
except ImportError as _ort_exc:  # pragma: no cover
    raise ImportError("onnxruntime is required by app.core.model_utils") from _ort_exc


def _cuda_provider_tuple() -> tuple[str, dict[str, int | str]]:
    return (
        "CUDAExecutionProvider",
        {
            "device_id": int(getattr(settings, "CUDA_DEVICE_ID", 0)),
            "gpu_mem_limit": int(settings.ONNX_VRAM_LIMIT_BYTES),
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
        },
    )


def create_onnx_session_from_bytes(model_bytes: bytes) -> ort.InferenceSession:
    """Consolidated ONNX InferenceSession factory creating session from in-memory byte buffer."""
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = getattr(settings, "ONNX_INTRA_THREADS", 1)
    session_options.inter_op_num_threads = getattr(settings, "ONNX_INTER_THREADS", 1)
    session_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    session_options.use_deterministic_compute = True

    if settings.REQUIRE_CUDA:
        assert_cuda_ready()
        providers = [_cuda_provider_tuple(), "CPUExecutionProvider"]
        session = ort.InferenceSession(
            model_bytes, session_options, providers=providers
        )
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError(
                "REQUIRE_CUDA=true but CUDAExecutionProvider is not active "
                "in InferenceSession"
            )
        return session

    available_providers = ort.get_available_providers()
    providers = []
    if "CoreMLExecutionProvider" in available_providers:
        providers.append("CoreMLExecutionProvider")
    if "CUDAExecutionProvider" in available_providers:
        preload_cuda_runtime()
        try:
            _preload_torch_cuda_libs()
        except Exception:
            pass
        providers.append(_cuda_provider_tuple())
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(model_bytes, session_options, providers=providers)

