import json
import logging
import math
import re
import time
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests
from django.conf import settings

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
RETRYABLE_EXCEPTIONS = (
    requests.exceptions.SSLError,
    requests.exceptions.Timeout,
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)
MAX_RETRY_DELAY = 10.0


class LLMClientError(RuntimeError):
    """LLM 调用或响应解析失败时抛出的业务异常。"""


def build_chat_completions_url(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def parse_retry_after(header_value: Optional[str]) -> Optional[float]:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, MAX_RETRY_DELAY)


def extract_json_object(raw_content: str) -> Dict[str, Any]:
    text = raw_content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not brace_match:
            raise LLMClientError("LLM 响应中未找到合法 JSON 对象")
        try:
            parsed = json.loads(brace_match.group(0))
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM JSON 解析失败: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMClientError("LLM 返回的 JSON 顶层必须为对象")
    return parsed


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def align_span_offsets(
    source_text: str,
    raw_spans: List[Dict[str, Any]],
    allowed_labels: List[str],
) -> List[Dict[str, Any]]:
    """将模型输出的实体文本对齐为原文中的合法、非重叠字符偏移量。"""
    allowed = set(allowed_labels)
    occupied: List[tuple[int, int]] = []
    search_from: Dict[str, int] = {}
    aligned: List[Dict[str, Any]] = []

    # 优先对齐更长的实体片段，避免短实体先占坑导致长实体被重叠过滤
    candidates = sorted(
        ((idx, item) for idx, item in enumerate(raw_spans) if isinstance(item, dict)),
        key=lambda pair: (-len(str(pair[1].get("text", ""))), pair[0]),
    )

    for _, item in candidates:
        label = str(item.get("label", "")).strip()
        mention = str(item.get("text", ""))
        if not mention or label not in allowed:
            continue

        start = item.get("start_offset")
        end = item.get("end_offset")
        explicit_valid = (
            _is_real_int(start)
            and _is_real_int(end)
            and 0 <= start < end <= len(source_text)
            and source_text[start:end] == mention
            and all(end <= s or start >= e for s, e in occupied)
        )
        if not explicit_valid:
            cursor = search_from.get(mention, 0)
            found_start = -1
            while cursor <= len(source_text) - len(mention):
                idx = source_text.find(mention, cursor)
                if idx == -1:
                    break
                candidate_end = idx + len(mention)
                if all(candidate_end <= s or idx >= e for s, e in occupied):
                    found_start = idx
                    break
                cursor = idx + 1
            if found_start == -1:
                continue
            start = found_start
            end = found_start + len(mention)
            search_from[mention] = end

        occupied.append((start, end))
        aligned.append({"label": label, "start_offset": start, "end_offset": end})

    aligned.sort(key=lambda item: (item["start_offset"], item["end_offset"]))
    return aligned


@dataclass
class LLMClient:
    provider: str
    api_key: str
    base_url: str
    model: str
    timeout: int
    max_retries: int = 2
    retry_backoff: float = 1.0

    @classmethod
    def from_settings(cls) -> "LLMClient":
        return cls(
            provider=str(getattr(settings, "LLM_PROVIDER", "mock")).strip().lower(),
            api_key=str(getattr(settings, "LLM_API_KEY", "")).strip(),
            base_url=str(getattr(settings, "LLM_BASE_URL", "https://api.deepseek.com")).strip(),
            model=str(getattr(settings, "LLM_MODEL", "deepseek-chat")).strip(),
            timeout=int(getattr(settings, "LLM_PRELABEL_TIMEOUT", 30)),
            max_retries=max(0, int(getattr(settings, "LLM_PRELABEL_MAX_RETRIES", 2))),
            retry_backoff=max(0.0, float(getattr(settings, "LLM_PRELABEL_RETRY_BACKOFF", 1.0))),
        )

    def predict(
        self,
        text: str,
        task_type: str,
        allowed_labels: Optional[List[str]] = None,
        single_class: bool = False,
    ) -> List[Dict[str, Any]]:
        labels = allowed_labels or []
        if self.provider == "mock":
            return self._predict_mock(text, task_type, labels, single_class=single_class)
        if self.provider == "openai":
            return self._predict_openai(text, task_type, labels, single_class=single_class)
        raise LLMClientError(f"不支持的 LLM_PROVIDER: {self.provider}")

    def _predict_mock(
        self,
        text: str,
        task_type: str,
        allowed_labels: List[str],
        single_class: bool = False,
    ) -> List[Dict[str, Any]]:
        if task_type == "Category":
            if not allowed_labels:
                return []
            matched = [{"label": lbl} for lbl in allowed_labels if lbl in text]
            if not matched:
                idx = zlib.crc32(text.encode("utf-8")) % len(allowed_labels)
                matched = [{"label": allowed_labels[idx]}]
            return matched[:1] if single_class else matched[:2]

        if task_type == "Span":
            if not allowed_labels:
                return []
            tokens = [m.group(0) for m in re.finditer(r"[\u4e00-\u9fff]{2,4}|[A-Za-z][A-Za-z0-9_-]{2,}", text)]
            if not tokens:
                return []
            raw_spans = []
            for idx, token in enumerate(tokens[:2]):
                label = allowed_labels[(zlib.crc32(token.encode("utf-8")) + idx) % len(allowed_labels)]
                raw_spans.append({"text": token, "label": label})
            return align_span_offsets(text, raw_spans, allowed_labels)

        if task_type == "Text":
            return [{"text": f"[MOCK] {text[:80]}"}]

        raise LLMClientError(f"不支持的 task_type: {task_type}")

    def _build_messages(
        self,
        text: str,
        task_type: str,
        allowed_labels: List[str],
        single_class: bool,
    ) -> List[Dict[str, str]]:
        if task_type == "Category":
            mode = "只返回最匹配的 1 个标签" if single_class else "返回 1 个或多个匹配标签"
            instruction = (
                f"你是文本分类标注助手。只能从以下候选标签中选择：{json.dumps(allowed_labels, ensure_ascii=False)}。"
                f"请{mode}，严格输出 JSON：{{\"labels\": [\"标签名\"]}}。"
            )
        elif task_type == "Span":
            instruction = (
                f"你是命名实体/序列标注助手。只能使用以下标签：{json.dumps(allowed_labels, ensure_ascii=False)}。"
                "请抽取原文中真实出现的实体片段，如同一实体在原文出现多次且均需标注，请在 spans 中按出现顺序分别列出。"
                "严格输出 JSON：{\"spans\": [{\"text\": \"实体原文\", \"label\": \"标签名\"}]}。"
                "如果没有实体，返回 {\"spans\": []}。"
            )
        elif task_type == "Text":
            instruction = "你是文本标注助手。请根据输入文本生成简洁准确的标注结果，严格输出 JSON：{\"text\": \"结果\"}。"
        else:
            raise LLMClientError(f"不支持的 task_type: {task_type}")

        return [
            {"role": "system", "content": instruction},
            {"role": "user", "content": text},
        ]

    def _post_with_retry(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> requests.Response:
        max_retries = max(0, int(self.max_retries))
        base_backoff = max(0.0, float(self.retry_backoff))

        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            except RETRYABLE_EXCEPTIONS as exc:
                if attempt >= max_retries:
                    raise LLMClientError(
                        f"LLM 请求异常（共尝试 {attempt + 1} 次）: {exc.__class__.__name__}: {exc}"
                    ) from exc
                delay = min(base_backoff * (2 ** attempt), MAX_RETRY_DELAY)
                logger.warning(
                    "LLM 请求遇到可重试异常 (%s)，%.2fs 后进行第 %d/%d 次重试: %s",
                    exc.__class__.__name__,
                    delay,
                    attempt + 1,
                    max_retries,
                    exc,
                )
                time.sleep(delay)
                continue
            except requests.RequestException as exc:
                raise LLMClientError(f"LLM 请求异常: {exc.__class__.__name__}: {exc}") from exc

            if resp.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= max_retries:
                    raise LLMClientError(
                        f"LLM 接口返回 HTTP {resp.status_code}（共尝试 {attempt + 1} 次）: {resp.text[:200]}"
                    )
                retry_after = parse_retry_after(resp.headers.get("Retry-After"))
                delay = retry_after if retry_after is not None else min(base_backoff * (2 ** attempt), MAX_RETRY_DELAY)
                logger.warning(
                    "LLM 接口返回 HTTP %d，%.2fs 后进行第 %d/%d 次重试",
                    resp.status_code,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
                continue

            if resp.status_code >= 400:
                raise LLMClientError(f"LLM 接口返回 HTTP {resp.status_code}: {resp.text[:200]}")

            return resp

        raise LLMClientError("LLM 请求重试已耗尽")

    def _predict_openai(
        self,
        text: str,
        task_type: str,
        allowed_labels: List[str],
        single_class: bool = False,
    ) -> List[Dict[str, Any]]:
        if not self.api_key:
            raise LLMClientError("LLM_PROVIDER=openai 时必须设置环境变量 LLM_API_KEY")

        url = build_chat_completions_url(self.base_url)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": self._build_messages(text, task_type, allowed_labels, single_class),
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        resp = self._post_with_retry(url, headers, payload)

        try:
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"LLM 响应结构异常: {exc}") from exc

        parsed = extract_json_object(content)

        if task_type == "Category":
            allowed = set(allowed_labels)
            items = parsed.get("labels", [])
            if not isinstance(items, list):
                return []
            deduped: List[str] = []
            for item in items:
                label = str(item).strip()
                if label in allowed and label not in deduped:
                    deduped.append(label)
            if single_class:
                deduped = deduped[:1]
            return [{"label": label} for label in deduped]

        if task_type == "Span":
            raw_spans = parsed.get("spans", [])
            if not isinstance(raw_spans, list):
                return []
            return align_span_offsets(text, raw_spans, allowed_labels)

        if task_type == "Text":
            result_text = str(parsed.get("text", "")).strip()
            return [{"text": result_text}] if result_text else []

        raise LLMClientError(f"不支持的 task_type: {task_type}")