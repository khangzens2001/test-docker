"""Torch-free AWS S3 storage helpers for CPU-only workers and background upload."""
from __future__ import annotations

import mimetypes
import os
import shutil
import threading
from urllib.parse import urlparse

AWS_REGION = os.getenv("AWS_REGION", "ap-northeast-1")
AWS_S3_BUCKET = (
    os.getenv("AWS_S3_BUCKET")
    or os.getenv("S3_BUCKET")
    or "ut-3d-lidar-dev"
)
AWS_ACCESS_KEY_ID = (
    os.getenv("AWS_ACCESS_KEY_ID")
    or os.getenv("S3_ACCESS_KEY_ID")
    or ""
)
AWS_SECRET_ACCESS_KEY = (
    os.getenv("AWS_SECRET_ACCESS_KEY")
    or os.getenv("S3_SECRET_ACCESS_KEY")
    or ""
)
AWS_ENDPOINT_URL = (
    os.getenv("AWS_ENDPOINT_URL")
    or os.getenv("S3_ENDPOINT_URL")
    or ""
)
S3_PRESIGN_EXPIRES = int(
    os.getenv("AWS_PRESIGN_EXPIRES")
    or os.getenv("S3_PRESIGN_EXPIRES")
    or str(7 * 24 * 3600)
)
S3_PUBLIC_BASE_URL = (
    os.getenv("AWS_PUBLIC_BASE_URL")
    or os.getenv("S3_PUBLIC_BASE_URL")
    or ""
)

_client = None
_lock = threading.Lock()


def is_s3_configured() -> bool:
    return bool(AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY)


def get_s3_client():
    global _client
    if _client is None:
        with _lock:
            if _client is None:
                import boto3
                from botocore.config import Config

                client_kwargs = {
                    "service_name": "s3",
                    "aws_access_key_id": AWS_ACCESS_KEY_ID,
                    "aws_secret_access_key": AWS_SECRET_ACCESS_KEY,
                }
                if AWS_ENDPOINT_URL:
                    client_kwargs["endpoint_url"] = AWS_ENDPOINT_URL
                    client_kwargs["region_name"] = AWS_REGION
                    client_kwargs["config"] = Config(
                        signature_version="s3v4",
                        max_pool_connections=16,
                    )
                else:
                    client_kwargs["region_name"] = AWS_REGION
                    client_kwargs["config"] = Config(
                        signature_version="s3v4",
                        max_pool_connections=16,
                    )
                _client = boto3.client(**client_kwargs)
    return _client


def upload_to_s3(local_path: str, key: str) -> dict:
    size = os.path.getsize(local_path) if os.path.exists(local_path) else 0
    if not is_s3_configured():
        return {
            "bucket": "local",
            "key": key,
            "s3_key": key,
            "size": size,
            "etag": "local",
            "presigned_url": f"file://{os.path.abspath(local_path)}",
            "expires_in": 0,
            "local_path": os.path.abspath(local_path),
        }
    client = get_s3_client()
    content_type, _ = mimetypes.guess_type(local_path)
    if not content_type:
        content_type = "application/octet-stream"

    with open(local_path, "rb") as f:
        put = client.put_object(
            Bucket=AWS_S3_BUCKET,
            Key=key,
            Body=f,
            ContentType=content_type,
        )
    url = client.generate_presigned_url(
        "get_object",
        Params={"Bucket": AWS_S3_BUCKET, "Key": key},
        ExpiresIn=S3_PRESIGN_EXPIRES,
    )
    public_url = (
        f"{S3_PUBLIC_BASE_URL.rstrip('/')}/{key}"
        if S3_PUBLIC_BASE_URL
        else None
    )
    result = {
        "bucket": AWS_S3_BUCKET,
        "key": key,
        "s3_key": key,
        "size": int(size),
        "etag": str(put.get("ETag", "")).strip('"'),
        "presigned_url": url,
        "expires_in": S3_PRESIGN_EXPIRES,
    }
    if public_url:
        result["public_url"] = public_url
    return result


def download_to_file(url: str, dest: str, timeout: float = 120.0) -> str:
    """Download a presigned/http(s)/file:// URL to dest."""
    parsed = urlparse(url)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if parsed.scheme == "file":
        shutil.copy2(parsed.path, dest)
        return dest
    import requests

    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    return dest


# Aliases for backwards compatibility during migration
upload_to_r2 = upload_to_s3
is_storage_configured = is_s3_configured
r2_configured = is_s3_configured
STORAGE_BUCKET = AWS_S3_BUCKET
STORAGE_ACCESS_KEY_ID = AWS_ACCESS_KEY_ID
STORAGE_SECRET_ACCESS_KEY = AWS_SECRET_ACCESS_KEY
STORAGE_ENDPOINT_URL = AWS_ENDPOINT_URL
STORAGE_PRESIGN_EXPIRES = S3_PRESIGN_EXPIRES
STORAGE_PUBLIC_BASE_URL = S3_PUBLIC_BASE_URL
R2_BUCKET = AWS_S3_BUCKET
R2_ENDPOINT_URL = AWS_ENDPOINT_URL
R2_PRESIGN_EXPIRES = S3_PRESIGN_EXPIRES
R2_PUBLIC_BASE_URL = S3_PUBLIC_BASE_URL

