import os

# DevOps/SRE: Default threading env vars at import time (optimized for single-job RunPod Serverless worker;
# override OMP_NUM_THREADS=1 via env var when running multi-worker Celery/API servers).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VIO_CV_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("ARROW_IO_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("ORT_NUM_THREADS", "2")

from pathlib import Path
import subprocess
from typing import List, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def resolve_model_weights_path(raw_path: str, start_dir: Path | None = None) -> str:
    """Giải quyết đường dẫn tệp trọng số qua biến môi trường, chuỗi thư mục cha và Git common-dir (hỗ trợ .worktrees/)."""
    env_override = os.environ.get("DEPTHOR_ONNX_PATH", "").strip()
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override).expanduser())

    p_raw = Path(raw_path).expanduser()
    if p_raw.is_absolute():
        candidates.append(p_raw)

    base = Path(start_dir).resolve() if start_dir is not None else Path(__file__).resolve().parent
    rel_subpath = Path("weights") / p_raw.name if p_raw.name else Path("weights/depthor.onnx")

    # 1. Duyệt ngược toàn bộ chuỗi thư mục cha (bắt được repo_root khi worktree nằm trong repo_root/.worktrees/<name>)
    if not p_raw.is_absolute():
        for ancestor in [base, *base.parents]:
            candidates.append(ancestor / p_raw)
            candidates.append(ancestor / rel_subpath)

        # 2. Truy vấn git rev-parse --git-common-dir cho các worktree nằm ngoài cây thư mục repo gốc
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--git-common-dir"],
                cwd=str(base),
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                git_common = Path(proc.stdout.strip())
                if not git_common.is_absolute():
                    git_common = (base / git_common).resolve()
                main_repo_root = git_common.parent
                candidates.append(main_repo_root / p_raw)
                candidates.append(main_repo_root / rel_subpath)
        except Exception:
            pass

    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0:
                return str(cand.resolve())
        except OSError:
            continue
    return str(p_raw)


class Settings(BaseSettings):
    PROJECT_NAME: str = "Lidar Room Scan Server"
    API_V1_STR: str = "/api/v1"

    DEBUG: bool = False
    # ENV_MODE defaults to "local" so a bare `Settings()` on a fresh checkout
    # does NOT crash at import time. Production deployments MUST set
    # ENV_MODE=production explicitly via env var, at which point the
    # `_fill_paths_and_validate` model_validator enforces a strong secret.
    ENV_MODE: str = "local"
    JWT_SECRET_KEY: str = "change_me_in_production"
    JWT_ALGORITHM: str = "HS256"

    CORS_ORIGINS: List[str] = Field(default_factory=list)
    # Trusted proxy hosts for ProxyHeadersMiddleware (empty = do not trust
    # X-Forwarded-For at all). Populate with your load balancer IP(s) in
    # production (see Task 6 notes).
    TRUSTED_HOSTS: List[str] = Field(default_factory=list)

    DATA_DIR: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data",
    )
    UPLOAD_DIR: str = ""
    SESSION_DIR: str = ""

    DATABASE_URL: str = ""

    UPLOAD_MAX_SIZE: int = 300 * 1024 * 1024
    EXTRACT_MAX_SIZE: int = 1500 * 1024 * 1024
    MAX_COMPRESSION_RATIO: float = 20.0
    MIN_DISK_SPACE_GB: float = 5.0
    MAX_ZIP_ENTRIES: int = 10_000

    REDIS_URL: Optional[str] = None
    CELERY_BROKER_URL: Optional[str] = None

    ONNX_INTRA_THREADS: int = 2
    ONNX_INTER_THREADS: int = 2
    ONNX_VRAM_LIMIT_BYTES: int = 4 * 1024 * 1024 * 1024
    CUDA_DEVICE_ID: int = 0
    MODEL_WEIGHTS_SHA: str = "dedb808acf10819c47aae81523e67622d290386cca1f53918fab142f415fb16e"
    ENABLE_TOF_PIPELINE: bool = True
    ENABLE_SERVER_VIO: bool = True
    REQUIRE_CUDA: bool = False
    MODEL_WEIGHTS_PATH: str = "weights/depthor.onnx"
    ALLOW_DUMMY_DEPTHOR_FALLBACK: bool = False
    ENABLE_VGGT: bool = False
    PARALLEL_RECONSTRUCTION_ENABLED: bool = True
    MIN_PARALLEL_VRAM_GB: float = 11.0
    PARALLEL_RECONSTRUCTION_TIMEOUT_S: float = 300.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @model_validator(mode="after")
    def _fill_paths_and_validate(self) -> "Settings":
        self.MODEL_WEIGHTS_PATH = resolve_model_weights_path(self.MODEL_WEIGHTS_PATH)
        if not self.UPLOAD_DIR:
            self.UPLOAD_DIR = os.path.join(self.DATA_DIR, "uploads")
        if not self.SESSION_DIR:
            self.SESSION_DIR = os.path.join(self.DATA_DIR, "sessions")
        if not self.DATABASE_URL:
            self.DATABASE_URL = (
                f"sqlite+aiosqlite:///{os.path.join(self.DATA_DIR, 'server.db')}"
            )
        if not os.path.isabs(self.MODEL_WEIGHTS_PATH) and not os.path.exists(self.MODEL_WEIGHTS_PATH):
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            abs_weights = os.path.join(project_root, self.MODEL_WEIGHTS_PATH)
            if os.path.exists(abs_weights):
                self.MODEL_WEIGHTS_PATH = abs_weights

        if self.ENV_MODE == "production":
            if self.JWT_SECRET_KEY in {"", "change_me_in_production"} or len(
                self.JWT_SECRET_KEY
            ) < 32:
                raise ValueError(
                    "JWT_SECRET_KEY must be set to a strong value (>= 32 chars) "
                    "when ENV_MODE=production."
                )
        if not self.CELERY_BROKER_URL:
            if self.REDIS_URL:
                self.CELERY_BROKER_URL = self.REDIS_URL
            else:
                self.CELERY_BROKER_URL = "redis://localhost:6379/0"
        return self


settings = Settings()

os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.SESSION_DIR, exist_ok=True)
