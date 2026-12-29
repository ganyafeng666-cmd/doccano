import json
import uuid

from .celery_tasks import get_candidate_labels, prelabel_examples_task, resolve_task_type
from .pipeline.llm_client import LLMClient
from .pipeline.progress import get_progress, init_progress, save_progress
from .serializers import AutoLabelingConfigSerializer, PrelabelSubmitSerializer
import botocore.exceptions
import requests
from auto_labeling_pipeline.mappings import MappingTemplate
from auto_labeling_pipeline.menu import Options
from auto_labeling_pipeline.models import RequestModelFactory
from auto_labeling_pipeline.postprocessing import PostProcessor
from django.shortcuts import get_object_or_404
from django_drf_filepond.models import TemporaryUpload
from rest_framework import generics, status
from rest_framework.exceptions import ValidationError
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from .exceptions import (
    AWSTokenError,
    ResponseJSONDecodeError,
    SampleDataException,
    TemplateMappingError,
    URLConnectionError,
)
from .models import AutoLabelingConfig
from .pipeline.execution import execute_pipeline, get_label_collection
from .serializers import AutoLabelingConfigSerializer
from projects.models import Project
from projects.permissions import IsProjectAdmin, IsProjectMember


class TemplateListAPI(APIView):
    permission_classes = [IsAuthenticated & IsProjectAdmin]

    def get(self, request: Request, *args, **kwargs):
        task_name = request.query_params.get("task_name")
        options = Options.filter_by_task(task_name=task_name)
        option_names = [o.name for o in options]
        return Response(option_names, status=status.HTTP_200_OK)


class TemplateDetailAPI(APIView):
    permission_classes = [IsAuthenticated & IsProjectAdmin]

    def get(self, request, *args, **kwargs):
        option = Options.find(option_name=self.kwargs["option_name"])
        return Response(option.to_dict(), status=status.HTTP_200_OK)


class ConfigList(generics.ListCreateAPIView):
    serializer_class = AutoLabelingConfigSerializer
    pagination_class = None
    permission_classes = [IsAuthenticated & IsProjectAdmin]

    def get_queryset(self):
        return AutoLabelingConfig.objects.filter(project=self.kwargs["project_id"])

    def perform_create(self, serializer):
        serializer.save(project_id=self.kwargs["project_id"])


class ConfigDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = AutoLabelingConfig.objects.all()
    serializer_class = AutoLabelingConfigSerializer
    lookup_url_kwarg = "config_id"
    permission_classes = [IsAuthenticated & IsProjectAdmin]


class RestAPIRequestTesting(APIView):
    permission_classes = [IsAuthenticated & IsProjectAdmin]

    @property
    def project(self):
        return get_object_or_404(Project, pk=self.kwargs["project_id"])

    def create_model(self):
        model_name = self.request.data["model_name"]
        model_attrs = self.request.data["model_attrs"]
        try:
            model = RequestModelFactory.create(model_name, model_attrs)
            return model
        except Exception:
            model = RequestModelFactory.find(model_name)
            schema = model.schema()
            required_fields = ", ".join(schema["required"]) if "required" in schema else ""
            raise ValidationError(
                "The attributes does not match the model."
                "You need to correctly specify the required fields: {}".format(required_fields)
            )

    def send_request(self, model, example):
        try:
            return model.send(example)
        except requests.exceptions.ConnectionError:
            raise URLConnectionError
        except botocore.exceptions.ClientError:
            raise AWSTokenError()
        except json.decoder.JSONDecodeError:
            raise ResponseJSONDecodeError()
        except Exception as e:
            raise e

    def prepare_example(self):
        text = self.request.data["text"]
        if self.project.is_text_project:
            return text
        else:
            tu = TemporaryUpload.objects.get(upload_id=text)
            return tu.get_file_path()

    def post(self, *args, **kwargs):
        model = self.create_model()
        example = self.prepare_example()
        response = self.send_request(model=model, example=example)
        return Response(response, status=status.HTTP_200_OK)


class LabelExtractorTesting(APIView):
    permission_classes = [IsAuthenticated & IsProjectAdmin]

    def post(self, *args, **kwargs):
        response = self.request.data["response"]
        template = self.request.data["template"]
        task_type = self.request.data["task_type"]
        label_collection = get_label_collection(task_type)
        template = MappingTemplate(label_collection=label_collection, template=template)
        try:
            labels = template.render(response)
        except json.decoder.JSONDecodeError:
            raise TemplateMappingError()
        if not labels.dict():
            raise SampleDataException()
        return Response(labels.dict(), status=status.HTTP_200_OK)


class LabelMapperTesting(APIView):
    permission_classes = [IsAuthenticated & IsProjectAdmin]

    def post(self, *args, **kwargs):
        response = self.request.data["response"]
        task_type = self.request.data["task_type"]
        label_mapping = self.request.data["label_mapping"]
        label_collection = get_label_collection(task_type)
        labels = label_collection(response)
        post_processor = PostProcessor(label_mapping)
        labels = post_processor.transform(labels)
        return Response(labels.dict(), status=status.HTTP_200_OK)


class AutomatedLabeling(generics.CreateAPIView):
    permission_classes = [IsAuthenticated & IsProjectMember]
    swagger_schema = None

    def create(self, request, *args, **kwargs):
        project = get_object_or_404(Project, pk=self.kwargs["project_id"])
        example = project.examples.get(pk=self.request.query_params["example"])
        configs = AutoLabelingConfig.objects.filter(project=project)
        # Todo: make async calls or celery tasks to reduce waiting time.
        for config in configs:
            labels = execute_pipeline(example.data, config=config)
            labels.save(project, example, self.request.user)
        return Response({"ok": True}, status=status.HTTP_201_CREATED)
class PrelabelSubmitAPI(APIView):
    permission_classes = [IsAuthenticated & IsProjectAdmin]

    def post(self, request: Request, *args, **kwargs):
        serializer = PrelabelSubmitSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        params = serializer.validated_data

        project = get_object_or_404(Project, pk=self.kwargs["project_id"])
        if not project.is_text_project:
            return Response(
                {"detail": "当前异步 LLM 预标注仅支持文本项目。"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            task_type = resolve_task_type(project, params.get("task_type"))
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        if task_type in ("Category", "Span") and not get_candidate_labels(project, task_type):
            return Response(
                {"detail": f"请先在项目中配置 {task_type} 标签类型后再发起预标注。"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if "example_ids" in params:
            example_ids = list(
                project.examples.filter(pk__in=params["example_ids"]).order_by("id").values_list("id", flat=True)
            )
        else:
            example_ids = list(
                project.examples.order_by("id").values_list("id", flat=True)[: params["limit"]]
            )

        if not example_ids:
            return Response({"detail": "未找到可处理的样本。"}, status=status.HTTP_400_BAD_REQUEST)

        client = LLMClient.from_settings()
        task_id = str(uuid.uuid4())
        initial_state = init_progress(
            task_id=task_id,
            project_id=project.id,
            task_type=task_type,
            total=len(example_ids),
            provider=client.provider,
            model=client.model,
            skip_labeled=params["skip_labeled"],
            dry_run=params["dry_run"],
        )

        try:
            prelabel_examples_task.apply_async(
                kwargs={
                    "project_id": project.id,
                    "user_id": request.user.id,
                    "example_ids": example_ids,
                    "task_type": task_type,
                    "skip_labeled": params["skip_labeled"],
                    "dry_run": params["dry_run"],
                },
                task_id=task_id,
            )
        except Exception as exc:
            initial_state["status"] = "FAILURE"
            initial_state["errors"].append(f"任务入队失败: {exc}")
            save_progress(initial_state)
            return Response(
                {"detail": "异步任务入队失败，请检查 RabbitMQ 与 Celery Worker 状态。"},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        return Response(initial_state, status=status.HTTP_202_ACCEPTED)


class PrelabelStatusAPI(APIView):
    permission_classes = [IsAuthenticated & IsProjectMember]

    def get(self, request: Request, *args, **kwargs):
        task_id = self.kwargs["task_id"]
        project_id = int(self.kwargs["project_id"])
        data = get_progress(task_id)
        if not data or int(data.get("project_id", -1)) != project_id:
            return Response({"detail": "未找到对应的预标注任务。"}, status=status.HTTP_404_NOT_FOUND)
        return Response(data, status=status.HTTP_200_OK)