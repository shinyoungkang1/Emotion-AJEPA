from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

EMBED_MODEL = "gemini-embedding-2-preview"
OUTPUT_DIMENSION = 3072
DEFAULT_VERTEX_LOCATION = "us-central1"
DEFAULT_GCS_PREFIX = "gs://rubrics-475416-emotion-embeddings-20260311/smoke"
DEFAULT_CREDENTIALS_PATHS = (
    r"\\wsl.localhost\Ubuntu-24.04\home\shin\emotion\.gcp\rubrics-475416-397a95739fab.json",
    r"\\wsl.localhost\Ubuntu-24.04\home\shin\rubrics\.gcp\rubrics-475416-397a95739fab.json",
)
DEFAULT_GSUTIL_PATHS = (
    r"C:\Users\shiny\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gsutil.cmd",
)

_MIME_OVERRIDES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".pdf": "application/pdf",
}


@dataclass(frozen=True)
class SmokeItem:
    sample_id: str
    dataset_id: str
    label: str
    modality: str
    source_path: str | None = None
    text: str | None = None
    duration_seconds: float | None = None


@dataclass(frozen=True)
class AuthContext:
    mode: str
    project: str
    location: str
    credentials_path: str
    gcs_prefix: str


def load_env_file(path: str | Path = ".env") -> dict[str, str]:
    env: dict[str, str] = {}
    env_path = Path(path)
    if not env_path.exists():
        return env
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def get_vertex_api_key() -> str:
    env = load_env_file()
    api_key = os.environ.get("VERTEX_AI_API_KEY") or env.get("VERTEX_AI_API_KEY")
    if not api_key:
        raise RuntimeError("VERTEX_AI_API_KEY is not set")
    return api_key


@lru_cache(maxsize=1)
def resolve_embed_model() -> str:
    env = load_env_file()
    return os.environ.get("VERTEX_EMBED_MODEL") or env.get("VERTEX_EMBED_MODEL") or EMBED_MODEL


def get_gsutil_path() -> str:
    env = load_env_file()
    candidate = os.environ.get("GSUTIL_BIN") or env.get("GSUTIL_BIN")
    if candidate and Path(candidate).exists():
        return candidate
    executables = ("gsutil", "gsutil.cmd") if os.name != "nt" else ("gsutil.cmd", "gsutil")
    for executable in executables:
        resolved = shutil.which(executable)
        if resolved:
            return resolved
    for candidate in DEFAULT_GSUTIL_PATHS:
        candidate_path = Path(candidate)
        if candidate_path.exists():
            if os.name != "nt" and candidate_path.suffix.lower() == ".cmd":
                unix_candidate = candidate_path.with_suffix("")
                if unix_candidate.exists():
                    return str(unix_candidate)
            return candidate
    raise RuntimeError("gsutil executable was not found")


def _read_service_account_project(credentials_path: str | None) -> str | None:
    if not credentials_path:
        return None
    try:
        payload = json.loads(Path(credentials_path).read_text(encoding="utf-8"))
    except Exception:
        return None
    project = payload.get("project_id")
    return str(project) if project else None


def get_gcloud_project() -> str | None:
    env = load_env_file()
    project = (
        os.environ.get("VERTEX_GEMINI_PROJECT")
        or os.environ.get("PROJECT_ID")
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("GCLOUD_PROJECT")
        or env.get("VERTEX_GEMINI_PROJECT")
        or env.get("PROJECT_ID")
        or env.get("GOOGLE_CLOUD_PROJECT")
        or env.get("GCLOUD_PROJECT")
    )
    if project:
        return project
    credentials_project = _read_service_account_project(get_credentials_path())
    if credentials_project:
        return credentials_project
    try:
        output = subprocess.check_output(
            ["gcloud", "config", "get-value", "project"],
            text=True,
        ).strip()
    except Exception:
        return None
    return output if output and output != "(unset)" else None


def get_vertex_location() -> str:
    env = load_env_file()
    return (
        os.environ.get("VERTEX_LOCATION")
        or env.get("VERTEX_LOCATION")
        or DEFAULT_VERTEX_LOCATION
    )


def get_credentials_path() -> str | None:
    env = load_env_file()
    path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or env.get(
        "GOOGLE_APPLICATION_CREDENTIALS"
    )
    if path and Path(path).exists():
        return path
    for candidate in DEFAULT_CREDENTIALS_PATHS:
        if Path(candidate).exists():
            return candidate
    return None


def resolve_auth_context() -> AuthContext:
    project = get_gcloud_project()
    if not project:
        raise RuntimeError("Google Cloud project is not configured")
    credentials_path = get_credentials_path()
    if not credentials_path:
        raise RuntimeError(
            "GOOGLE_APPLICATION_CREDENTIALS is not set and no default service-account file was found"
        )
    env = load_env_file()
    return AuthContext(
        mode="sdk",
        project=project,
        location=get_vertex_location(),
        credentials_path=credentials_path,
        gcs_prefix=(
            os.environ.get("VERTEX_EMBED_GCS_PREFIX")
            or env.get("VERTEX_EMBED_GCS_PREFIX")
            or DEFAULT_GCS_PREFIX
        ),
    )


def guess_mime_type(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[suffix]
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed:
        return guessed
    raise ValueError(f"Could not determine MIME type for {Path(path).as_posix()}")


def load_smoke_items(path: str | Path) -> list[SmokeItem]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        SmokeItem(
            sample_id=item["sample_id"],
            dataset_id=item["dataset_id"],
            label=item["label"],
            modality=item["modality"],
            source_path=item.get("source_path"),
            text=item.get("text"),
            duration_seconds=item.get("duration_seconds"),
        )
        for item in payload["smoke_items"]
    ]


def _encode_inline_data(path: str | Path) -> dict[str, str]:
    data = Path(path).read_bytes()
    return {
        "mimeType": guess_mime_type(path),
        "data": base64.b64encode(data).decode("ascii"),
    }


def build_embed_request(item: SmokeItem) -> dict[str, Any]:
    if item.modality == "text":
        content = {"parts": [{"text": item.text or ""}]}
        config: dict[str, Any] = {"outputDimensionality": OUTPUT_DIMENSION}
    else:
        if not item.source_path:
            raise ValueError(f"Missing source_path for {item.sample_id}")
        content = {"parts": [{"inlineData": _encode_inline_data(item.source_path)}]}
        config = {"outputDimensionality": OUTPUT_DIMENSION}
        if item.modality == "video":
            config["audioTrackExtraction"] = True

    return {
        "content": content,
        "embedContentConfig": config,
    }


def get_genai_client(auth_context: AuthContext) -> genai.Client:
    os.environ.setdefault(
        "GOOGLE_APPLICATION_CREDENTIALS",
        auth_context.credentials_path,
    )
    return genai.Client(
        vertexai=True,
        project=auth_context.project,
        location=auth_context.location,
    )


def run_model_canary(auth_context: AuthContext, model: str) -> dict[str, Any]:
    client = get_genai_client(auth_context)
    started = time.time()
    result = client.models.embed_content(
        model=model,
        contents="emotion smoke canary",
    )
    embedding = result.embeddings[0].values
    return {
        "model": model,
        "dimension": len(embedding),
        "request_seconds": round(time.time() - started, 3),
    }


def build_gcs_uri(item: SmokeItem, gcs_prefix: str) -> str:
    suffix = Path(item.source_path or "").suffix.lower()
    safe_name = f"{item.sample_id.replace(':', '_')}_{item.modality}{suffix}"
    return "/".join(
        [
            gcs_prefix.rstrip("/"),
            item.dataset_id,
            item.modality,
            safe_name,
        ]
    )


def upload_item_to_gcs(item: SmokeItem, gcs_prefix: str) -> str:
    if not item.source_path:
        raise ValueError(f"Missing source_path for {item.sample_id}")
    local_path = Path(item.source_path).resolve()
    gcs_uri = build_gcs_uri(item, gcs_prefix)
    gsutil_bin = get_gsutil_path()

    check = subprocess.run(
        [gsutil_bin, "-q", "stat", gcs_uri],
        capture_output=True,
    )
    if check.returncode == 0:
        return gcs_uri

    subprocess.run(
        [gsutil_bin, "-q", "cp", str(local_path), gcs_uri],
        check=True,
    )
    return gcs_uri


def request_embedding(
    item: SmokeItem,
    auth_context: AuthContext,
    model: str,
    max_attempts: int = 3,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        started = time.time()
        try:
            client = get_genai_client(auth_context)
            gcs_uri = None
            if item.modality == "text":
                result = client.models.embed_content(
                    model=model,
                    contents=item.text or "",
                )
            else:
                gcs_uri = upload_item_to_gcs(item, auth_context.gcs_prefix)
                part = types.Part.from_uri(
                    file_uri=gcs_uri,
                    mime_type=guess_mime_type(item.source_path or ""),
                )
                result = client.models.embed_content(
                    model=model,
                    contents=part,
                )

            embedding = result.embeddings[0].values
            if len(embedding) != OUTPUT_DIMENSION:
                raise RuntimeError(
                    f"Expected {OUTPUT_DIMENSION} dimensions, got {len(embedding)}"
                )
            return {
                "sample_id": item.sample_id,
                "dataset_id": item.dataset_id,
                "label": item.label,
                "modality": item.modality,
                "source_path": item.source_path,
                "text": item.text,
                "duration_seconds": item.duration_seconds,
                "gcs_uri": gcs_uri,
                "model": model,
                "output_dimension": OUTPUT_DIMENSION,
                "embedding": embedding,
                "request_seconds": round(time.time() - started, 3),
                "auth_mode": auth_context.mode,
                "vertex_project": auth_context.project,
                "vertex_location": auth_context.location,
            }
        except Exception as exc:
            last_error = exc
            if attempt + 1 < max_attempts:
                time.sleep(min(2 ** attempt, 10))
                continue
            raise RuntimeError(
                f"Embedding request failed for {item.sample_id}: {exc}"
            ) from exc

    if last_error is not None:
        raise RuntimeError(f"Embedding request failed for {item.sample_id}: {last_error}")
    raise RuntimeError(f"Embedding request exhausted retries for {item.sample_id}")


def existing_item_keys(path: str | Path) -> set[tuple[str, str]]:
    output_path = Path(path)
    if not output_path.exists():
        return set()
    item_keys: set[tuple[str, str]] = set()
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
                item_keys.add((row["sample_id"], row["modality"]))
            except Exception:
                continue
    return item_keys


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def load_embedding_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def evaluate_smoke_embeddings(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_modality: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_modality.setdefault(row["modality"], []).append(row)

    modality_similarity: dict[str, dict[str, float | int | None]] = {}
    for modality, items in by_modality.items():
        same_scores: list[float] = []
        diff_scores: list[float] = []
        for i, left in enumerate(items):
            for right in items[i + 1 :]:
                score = cosine_similarity(left["embedding"], right["embedding"])
                if left["label"] == right["label"]:
                    same_scores.append(score)
                else:
                    diff_scores.append(score)
        modality_similarity[modality] = {
            "count": len(items),
            "same_mean": round(sum(same_scores) / len(same_scores), 6)
            if same_scores
            else None,
            "different_mean": round(sum(diff_scores) / len(diff_scores), 6)
            if diff_scores
            else None,
            "margin": round(
                (sum(same_scores) / len(same_scores))
                - (sum(diff_scores) / len(diff_scores)),
                6,
            )
            if same_scores and diff_scores
            else None,
        }

    cross_modal_top1: dict[str, dict[str, float | int]] = {}
    modalities = sorted(by_modality)
    for source_modality in modalities:
        for target_modality in modalities:
            if source_modality == target_modality:
                continue
            source_items = by_modality[source_modality]
            target_items = by_modality[target_modality]
            correct = 0
            for source_item in source_items:
                best_match = max(
                    target_items,
                    key=lambda target_item: cosine_similarity(
                        source_item["embedding"], target_item["embedding"]
                    ),
                )
                if best_match["label"] == source_item["label"]:
                    correct += 1
            cross_modal_top1[f"{source_modality}_to_{target_modality}"] = {
                "queries": len(source_items),
                "top1_accuracy": round(correct / len(source_items), 6)
                if source_items
                else 0.0,
            }

    return {
        "modality_similarity": modality_similarity,
        "cross_modal_top1": cross_modal_top1,
    }


class OrderedWriter:
    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, row: dict[str, Any]) -> None:
        with self._lock:
            append_jsonl(self.output_path, row)
