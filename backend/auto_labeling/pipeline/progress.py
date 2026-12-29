import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import redis
from django.conf import settings
from django_celery_results.models import TaskResult

logger = logging.getLogger(__name__)

KEY_PREFIX = "auto_labeling:prelabel:"
MAX_ERROR_SAMPLES = 20
MAX_PREVIEW_SAMPLES = 20

_redis_clients: Dict[str, redis.Redis] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _progress_key(task_id: str) -> str:
    return f"{KEY_PREFIX}{task_id}"


def _progress_ttl() -> int:
    return int(getattr(settings, "LLM_PRELABEL_PROGRESS_TTL", 86400))


def get_redis_client() -> redis.Redis:
    url = settings.REDIS_URL
    client = _redis_clients.get(url)
    if client is None:
        client = redis.from_url(url, decode_responses=True, socket_connect_timeout=3, socket_timeout=3)
        _redis_clients[url] = client
    return client


def compute_progress(processed: int, total: int) -> float:
    if total <= 0:
        return 100.0
    return round(min(processed, total) / total * 100, 1)


def save_progress(state: Dict[str, Any]) -> None:
    state["updated_at"] = _now_iso()
    state["progress"] = compute_progress(state.get("processed", 0), state.get("total", 0))
    if len(state.get("errors", [])) > MAX_ERROR_SAMPLES:
        state["errors"] = state["errors"][:MAX_ERROR_SAMPLES]
    if len(state.get("preview", [])) > MAX_PREVIEW_SAMPLES:
        state["preview"] = state["preview"][:MAX_PREVIEW_SAMPLES]
    try:
        get_redis_client().set(
            _progress_key(state["task_id"]),
            json.dumps(state, ensure_ascii=False),
            ex=_progress_ttl(),
        )
    except redis.RedisError as exc:
        logger.warning("写入 Redis 预标注进度失败 task_id=%s: %s", state.get("task_id"), exc)


def init_progress(
    task_id: str,
    project_id: int,
    task_type: str,
    total: int,
    provider: str,
    model: str,
    skip_labeled: bool,
    dry_run: bool,
) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "task_id": task_id,
        "project_id": project_id,
        "task_type": task_type,
        "provider": provider,
        "model": model,
        "skip_labeled": skip_labeled,
        "dry_run": dry_run,
        "status": "PENDING",
        "total": total,
        "processed": 0,
        "succeeded": 0,
        "skipped": 0,
        "failed": 0,
        "created_labels": 0,
        "progress": 0.0,
        "errors": [],
        "preview": [],
        "started_at": None,
        "updated_at": _now_iso(),
        "finished_at": None,
    }
    save_progress(state)
    return state


def get_progress(task_id: str) -> Optional[Dict[str, Any]]:
    try:
        raw = get_redis_client().get(_progress_key(task_id))
        if raw:
            data = json.loads(raw)
            data["source"] = "redis"
            return data
    except (redis.RedisError, ValueError) as exc:
        logger.warning("读取 Redis 预标注进度失败 task_id=%s: %s", task_id, exc)

    record = TaskResult.objects.filter(task_id=task_id).first()
    if record is None:
        return None

    payload: Dict[str, Any] = {}
    if record.result:
        try:
            parsed = json.loads(record.result)
            if isinstance(parsed, dict):
                payload = parsed
        except (TypeError, ValueError):
            payload = {"raw_result": str(record.result)}
    payload.setdefault("task_id", task_id)
    payload.setdefault("status", record.status)
    payload["source"] = "django-db"
    return payload