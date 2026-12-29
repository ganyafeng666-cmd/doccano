import logging
import uuid
from typing import Any, Dict, List, Optional

from celery import shared_task
from django.contrib.auth import get_user_model

from projects.models import Project

from .pipeline.labels import Categories, Spans, Texts
from .pipeline.llm_client import LLMClient
from .pipeline.progress import MAX_PREVIEW_SAMPLES, _now_iso, init_progress, save_progress

logger = logging.getLogger(__name__)

PROJECT_TO_TASK_TYPE = {
    "DocumentClassification": "Category",
    "SequenceLabeling": "Span",
    "Seq2seq": "Text",
}

LABEL_COLLECTION_MAP = {
    "Category": Categories,
    "Span": Spans,
    "Text": Texts,
}


def resolve_task_type(project: Project, explicit_task_type: Optional[str] = None) -> str:
    if explicit_task_type:
        if explicit_task_type not in LABEL_COLLECTION_MAP:
            raise ValueError(f"不支持的 task_type: {explicit_task_type}")
        return explicit_task_type
    mapped = PROJECT_TO_TASK_TYPE.get(project.project_type)
    if not mapped:
        raise ValueError(f"当前项目类型 {project.project_type!r} 暂不支持自动预标注，请显式传入 task_type")
    return mapped


def get_candidate_labels(project: Project, task_type: str) -> List[str]:
    collection_cls = LABEL_COLLECTION_MAP[task_type]
    if task_type == "Text":
        return []
    return list(collection_cls.label_type.objects.filter(project=project).values_list("text", flat=True))


def _format_predictions(task_type: str, text: str, predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    formatted: List[Dict[str, Any]] = []
    for item in predictions:
        entry = dict(item)
        if task_type == "Span":
            start = entry.get("start_offset")
            end = entry.get("end_offset")
            if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
                entry["text"] = text[start:end]
        formatted.append(entry)
    return formatted


def _format_annotations(task_type: str, text: str, annotations: List[Any]) -> List[Dict[str, Any]]:
    if task_type == "Category":
        return [{"label": ann.label.text} for ann in annotations]
    if task_type == "Span":
        return [
            {
                "label": ann.label.text,
                "start_offset": ann.start_offset,
                "end_offset": ann.end_offset,
                "text": text[ann.start_offset : ann.end_offset],
            }
            for ann in annotations
        ]
    if task_type == "Text":
        return [{"text": ann.text} for ann in annotations]
    return []


@shared_task(bind=True, name="auto_labeling.prelabel_examples", acks_late=True)
def prelabel_examples_task(
    self,
    project_id: int,
    user_id: int,
    example_ids: List[int],
    task_type: Optional[str] = None,
    skip_labeled: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    task_id = self.request.id or str(uuid.uuid4())
    client = LLMClient.from_settings()
    state = init_progress(
        task_id=task_id,
        project_id=project_id,
        task_type=task_type or "",
        total=len(example_ids),
        provider=client.provider,
        model=client.model,
        skip_labeled=skip_labeled,
        dry_run=dry_run,
    )
    state["status"] = "RUNNING"
    state["started_at"] = _now_iso()
    save_progress(state)

    try:
        project = Project.objects.get(pk=project_id)
        user_model = get_user_model()
        user = user_model.objects.get(pk=user_id)
        resolved_type = resolve_task_type(project, task_type)
        state["task_type"] = resolved_type
        collection_cls = LABEL_COLLECTION_MAP[resolved_type]
        allowed_labels = get_candidate_labels(project, resolved_type)

        if resolved_type in ("Category", "Span") and not allowed_labels:
            raise ValueError(f"项目 {project_id} 尚未配置 {resolved_type} 标签类型")

        examples = list(project.examples.filter(pk__in=example_ids).order_by("id"))
        state["total"] = len(examples)
        single_class = bool(getattr(project, "single_class_classification", False))

        already_labeled_ids = set()
        if skip_labeled and examples:
            already_labeled_ids = set(
                collection_cls.model.objects.filter(
                    example_id__in=[ex.id for ex in examples]
                ).values_list("example_id", flat=True)
            )
        save_progress(state)
    except Exception as exc:
        state["status"] = "FAILURE"
        state["errors"].append(f"任务初始化失败: {exc}")
        state["finished_at"] = _now_iso()
        save_progress(state)
        logger.exception("异步预标注初始化失败 task_id=%s", task_id)
        raise

    for example in examples:
        if skip_labeled and example.id in already_labeled_ids:
            state["skipped"] += 1
            state["processed"] += 1
            save_progress(state)
            continue

        raw_text = getattr(example, "text", None)
        if raw_text is None:
            raw_text = example.data
        text = str(raw_text).strip()
        if not text:
            state["skipped"] += 1
            state["processed"] += 1
            save_progress(state)
            continue

        try:
            predictions = client.predict(
                text=text,
                task_type=resolved_type,
                allowed_labels=allowed_labels,
                single_class=single_class,
            )
            # 必须在 transform 之前格式化，避免 transform 原地替换为 ORM 实例导致无法 JSON 序列化
            formatted_predictions = _format_predictions(resolved_type, text, predictions)
            collection = collection_cls([dict(item) for item in predictions])
            annotations = collection.transform(project, example, user)
            annotations = collection.model.objects.filter_annotatable_labels(annotations, project)
            if annotations and not dry_run:
                collection.model.objects.bulk_create(annotations)
            if dry_run and len(state["preview"]) < MAX_PREVIEW_SAMPLES:
                state["preview"].append(
                    {
                        "example_id": example.id,
                        "text_excerpt": text[:120],
                        "predictions": formatted_predictions,
                        "would_create": _format_annotations(resolved_type, text, annotations),
                        "filtered_out": max(0, len(predictions) - len(annotations)),
                    }
                )
            state["created_labels"] += len(annotations)
            state["succeeded"] += 1
        except Exception as exc:
            state["failed"] += 1
            state["errors"].append(f"example_id={example.id}: {exc}")
            logger.warning("样本预标注失败 task_id=%s example_id=%s: %s", task_id, example.id, exc)
        finally:
            state["processed"] += 1
            save_progress(state)

    if state["total"] > 0 and state["failed"] == state["total"]:
        state["status"] = "FAILURE"
    elif state["failed"] > 0:
        state["status"] = "PARTIAL_SUCCESS"
    else:
        state["status"] = "SUCCESS"
    state["finished_at"] = _now_iso()
    save_progress(state)
    return state