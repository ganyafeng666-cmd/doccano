import json
from unittest.mock import MagicMock, patch

import redis
import requests
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from django_celery_results.models import TaskResult
from rest_framework import status
from rest_framework.test import APITestCase

from auto_labeling.celery_tasks import prelabel_examples_task
from auto_labeling.pipeline.llm_client import (
    LLMClient,
    LLMClientError,
    align_span_offsets,
    build_chat_completions_url,
    extract_json_object,
    parse_retry_after,
)
from auto_labeling.pipeline.progress import (
    MAX_PREVIEW_SAMPLES,
    get_progress,
    init_progress,
    save_progress,
)
from examples.models import Example
from label_types.models import CategoryType, SpanType
from labels.models import Category, Span
from projects.models import SequenceLabelingProject, TextClassificationProject


class FakeRedis:
    def __init__(self):
        self.store = {}

    def set(self, key, value, ex=None):
        self.store[key] = value

    def get(self, key):
        return self.store.get(key)


class LLMClientHelpersTests(SimpleTestCase):
    def test_build_chat_completions_url(self):
        self.assertEqual(
            build_chat_completions_url("https://api.deepseek.com"),
            "https://api.deepseek.com/v1/chat/completions",
        )
        self.assertEqual(
            build_chat_completions_url("https://example.com/v1/"),
            "https://example.com/v1/chat/completions",
        )
        self.assertEqual(
            build_chat_completions_url("https://example.com/v1/chat/completions"),
            "https://example.com/v1/chat/completions",
        )

    def test_parse_retry_after(self):
        self.assertEqual(parse_retry_after("0"), 0.0)
        self.assertEqual(parse_retry_after("2.5"), 2.5)
        self.assertEqual(parse_retry_after("999"), 10.0)
        self.assertIsNone(parse_retry_after(None))
        self.assertIsNone(parse_retry_after("-1"))
        self.assertIsNone(parse_retry_after("inf"))
        self.assertIsNone(parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT"))

    def test_extract_json_object(self):
        self.assertEqual(extract_json_object('{"labels": ["正面"]}'), {"labels": ["正面"]})
        self.assertEqual(
            extract_json_object('说明如下：\n```json\n{"labels": ["负面"]}\n```'),
            {"labels": ["负面"]},
        )
        self.assertEqual(
            extract_json_object('前置文本 {"text": "ok"} 尾注'),
            {"text": "ok"},
        )
        with self.assertRaises(LLMClientError):
            extract_json_object("没有 JSON")
        with self.assertRaises(LLMClientError):
            extract_json_object('["not-an-object"]')

    def test_align_span_offsets_prefers_longer_and_avoids_overlap(self):
        text = "张三在西安的西安电子科技大学学习，后来又去了西安。"
        # 故意把短实体放在长实体前面，验证不会被提前占坑
        raw_spans = [
            {"text": "西安", "label": "LOC"},
            {"text": "西安", "label": "LOC"},
            {"text": "西安电子科技大学", "label": "ORG"},
            {"text": "张三", "label": "PER", "start_offset": 99, "end_offset": 101},
            {"text": "不存在", "label": "ORG"},
            {"text": "学习", "label": "INVALID"},
        ]
        aligned = align_span_offsets(text, raw_spans, ["PER", "ORG", "LOC"])
        self.assertEqual(
            aligned,
            [
                {"label": "PER", "start_offset": 0, "end_offset": 2},
                {"label": "LOC", "start_offset": 3, "end_offset": 5},
                {"label": "ORG", "start_offset": 6, "end_offset": 14},
                {"label": "LOC", "start_offset": 22, "end_offset": 24},
            ],
        )

    def test_mock_predictions(self):
        cli = LLMClient(
            provider="mock", api_key="", base_url="https://api.deepseek.com", model="deepseek-chat", timeout=5
        )
        self.assertEqual(cli.predict("非常正面", "Category", ["正面", "负面"], single_class=True), [{"label": "正面"}])
        spans = cli.predict("华为研发团队在上海开会", "Span", ["ORG", "LOC"])
        self.assertTrue(spans)
        for s in spans:
            self.assertIn(s["label"], {"ORG", "LOC"})
            self.assertTrue(0 <= s["start_offset"] < s["end_offset"] <= len("华为研发团队在上海开会"))
        self.assertTrue(cli.predict("示例文本", "Text")[0]["text"].startswith("[MOCK]"))

    def test_retry_on_ssl_error_and_429(self):
        ok_resp = MagicMock(status_code=200, headers={})
        ok_resp.json.return_value = {"choices": [{"message": {"content": json.dumps({"labels": ["正面"]})}}]}
        r429 = MagicMock(status_code=429, headers={"Retry-After": "0"}, text="rate limit")

        cli = LLMClient(
            provider="openai",
            api_key="dummy",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            timeout=5,
            max_retries=2,
            retry_backoff=0.01,
        )
        with patch(
            "auto_labeling.pipeline.llm_client.requests.post",
            side_effect=[requests.exceptions.SSLError("eof"), r429, ok_resp],
        ) as mock_post, patch("auto_labeling.pipeline.llm_client.time.sleep") as mock_sleep:
            result = cli.predict("测试", "Category", ["正面", "负面"])

        self.assertEqual(result, [{"label": "正面"}])
        self.assertEqual(mock_post.call_count, 3)
        self.assertEqual(mock_sleep.call_args_list[0].args[0], 0.01)
        self.assertEqual(mock_sleep.call_args_list[1].args[0], 0.0)

    def test_no_retry_on_401(self):
        r401 = MagicMock(status_code=401, headers={}, text="invalid key")
        cli = LLMClient(
            provider="openai",
            api_key="bad",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            timeout=5,
            max_retries=2,
            retry_backoff=0.01,
        )
        with patch("auto_labeling.pipeline.llm_client.requests.post", return_value=r401) as mock_post:
            with self.assertRaises(LLMClientError):
                cli.predict("测试", "Category", ["正面", "负面"])
        self.assertEqual(mock_post.call_count, 1)


class ProgressTests(TestCase):
    def test_preview_truncated_to_max_samples(self):
        fake = FakeRedis()
        with patch("auto_labeling.pipeline.progress.get_redis_client", return_value=fake):
            state = init_progress("t-trunc", 1, "Category", 30, "mock", "deepseek-chat", False, True)
            state["preview"] = [{"example_id": i} for i in range(MAX_PREVIEW_SAMPLES + 10)]
            save_progress(state)
            loaded = get_progress("t-trunc")

        self.assertEqual(loaded["source"], "redis")
        self.assertEqual(len(loaded["preview"]), MAX_PREVIEW_SAMPLES)

    def test_fallback_to_django_db_when_redis_unavailable(self):
        TaskResult.objects.create(
            task_id="t-db-only",
            status="SUCCESS",
            result=json.dumps({"task_id": "t-db-only", "project_id": 7, "status": "SUCCESS", "progress": 100.0}),
        )
        with patch("auto_labeling.pipeline.progress.get_redis_client", side_effect=redis.RedisError("down")):
            loaded = get_progress("t-db-only")

        self.assertEqual(loaded["source"], "django-db")
        self.assertEqual(loaded["project_id"], 7)
        self.assertEqual(loaded["status"], "SUCCESS")


@override_settings(LLM_PROVIDER="mock")
class PrelabelTaskAndAPITests(APITestCase):
    def setUp(self):
        user_model = get_user_model()
        self.admin = user_model.objects.create_superuser(
            username="prelabel_admin", email="admin@example.com", password="password"
        )
        self.outsider = user_model.objects.create_user(
            username="outsider", email="out@example.com", password="password"
        )
        self.cat_project = TextClassificationProject.objects.create(
            name="cat_unit", description="d", project_type="DocumentClassification", created_by=self.admin
        )
        self.cat_pos = CategoryType.objects.create(project=self.cat_project, text="正面")
        self.cat_neg = CategoryType.objects.create(project=self.cat_project, text="负面")
        self.cat_ex1 = Example.objects.create(project=self.cat_project, text="非常正面")
        self.cat_ex2 = Example.objects.create(project=self.cat_project, text="非常负面")
        Category.objects.create(example=self.cat_ex1, label=self.cat_pos, user=self.admin)

        self.span_project = SequenceLabelingProject.objects.create(
            name="span_unit", description="d", project_type="SequenceLabeling", created_by=self.admin
        )
        SpanType.objects.create(project=self.span_project, text="PER")
        SpanType.objects.create(project=self.span_project, text="ORG")
        SpanType.objects.create(project=self.span_project, text="LOC")
        self.span_ex = Example.objects.create(
            project=self.span_project, text="张三在西安的西安电子科技大学学习，后来又去了西安。"
        )

    def test_category_dry_run_preview_and_no_db_write(self):
        fake = FakeRedis()
        with patch("auto_labeling.pipeline.progress.get_redis_client", return_value=fake):
            result = prelabel_examples_task.apply(
                kwargs={
                    "project_id": self.cat_project.id,
                    "user_id": self.admin.id,
                    "example_ids": [self.cat_ex1.id, self.cat_ex2.id],
                    "skip_labeled": False,
                    "dry_run": True,
                },
                task_id="task-cat-dry",
            ).get()

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["created_labels"], 1)
        self.assertEqual(len(result["preview"]), 2)
        self.assertEqual(result["preview"][0]["would_create"], [])
        self.assertEqual(result["preview"][0]["filtered_out"], 1)
        self.assertEqual(result["preview"][1]["would_create"], [{"label": "负面"}])
        self.assertEqual(Category.objects.filter(example__project=self.cat_project).count(), 1)

    def test_span_dry_run_does_not_mutate_predictions_or_db(self):
        fake = FakeRedis()
        mock_preds = [
            {"label": "PER", "start_offset": 0, "end_offset": 2},
            {"label": "LOC", "start_offset": 3, "end_offset": 5},
            {"label": "ORG", "start_offset": 6, "end_offset": 14},
            {"label": "LOC", "start_offset": 22, "end_offset": 24},
        ]
        with patch("auto_labeling.pipeline.progress.get_redis_client", return_value=fake), patch.object(
            LLMClient, "predict", return_value=mock_preds
        ):
            result = prelabel_examples_task.apply(
                kwargs={
                    "project_id": self.span_project.id,
                    "user_id": self.admin.id,
                    "example_ids": [self.span_ex.id],
                    "skip_labeled": False,
                    "dry_run": True,
                },
                task_id="task-span-dry",
            ).get()

        # 确认 JSON 序列化未因 transform() 原地修改 ORM 对象而报错
        json.dumps(result)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(len(result["preview"][0]["would_create"]), 4)
        self.assertEqual(result["preview"][0]["would_create"][2]["text"], "西安电子科技大学")
        self.assertEqual(Span.objects.filter(example__project=self.span_project).count(), 0)

    def test_submit_and_status_permissions_and_cross_project_isolation(self):
        fake = FakeRedis()
        url = f"/v1/projects/{self.cat_project.id}/auto-labeling/prelabel"

        self.client.force_authenticate(user=self.outsider)
        self.assertEqual(self.client.post(url, {}, format="json").status_code, status.HTTP_403_FORBIDDEN)

        self.client.force_authenticate(user=self.admin)
        with patch("auto_labeling.pipeline.progress.get_redis_client", return_value=fake), patch(
            "auto_labeling.views.prelabel_examples_task.apply_async"
        ) as mock_apply:
            resp = self.client.post(url, {"dry_run": True, "limit": 10}, format="json")

        self.assertEqual(resp.status_code, status.HTTP_202_ACCEPTED)
        self.assertEqual(mock_apply.call_count, 1)
        task_id = resp.data["task_id"]

        with patch("auto_labeling.pipeline.progress.get_redis_client", return_value=fake):
            ok = self.client.get(f"{url}/{task_id}")
            cross = self.client.get(f"/v1/projects/{self.span_project.id}/auto-labeling/prelabel/{task_id}")

        self.assertEqual(ok.status_code, status.HTTP_200_OK)
        self.assertEqual(cross.status_code, status.HTTP_404_NOT_FOUND)