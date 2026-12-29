# Doccano 异步 LLM 预标注（`auto_labeling`）

基于 Doccano 后端 `auto_labeling` 模块扩展的异步预标注链路（分支：`feat/enterprise-upgrade`），通过 Celery + RabbitMQ 解耦耗时的大模型推理请求，使用 Redis 缓存任务进度并在故障或未命中时回退至 `django-db`（`django_celery_results.TaskResult`），支持 OpenAI 兼容协议接口（如 DeepSeek）与本地 `mock` 模式。

---

## 1. 核心特性

- **异步任务调度**：通过 Celery 任务 `auto_labeling.prelabel_examples` 异步执行批量预标注；提交接口返回 `HTTP 202 Accepted` 及完整初始进度对象 `initial_state`。
- **双模式 LLM 接入**：支持 `mock`（本地确定性调试，无需外部密钥）与 `openai`（兼容 OpenAI Chat Completions 协议，固定 `temperature: 0` 与 `response_format: {"type": "json_object"}`）。
- **稳健重试与退避**：基于 `requests` 针对 HTTP `429/500/502/503/504` 及 `SSLError`、`Timeout`、`ConnectionError`、`ChunkedEncodingError` 自动重试；遇到数值型 `Retry-After` 优先采用，否则执行指数退避 `min(base_backoff * 2^attempt, 10.0)`，单次等待上限 `10.0s`。
- **JSON 容错与 `Span` 偏移对齐**：解析模型输出时支持剥离 Markdown 代码块并回退提取首个 `{...}` 对象；序列标注通过 `align_span_offsets` 按实体长度降序贪心匹配，校验并修复为原文中的合法非重叠字符偏移，避免短词抢占导致长词被过滤。
- **进度缓存与降级**：进度写入 Redis（键前缀 `auto_labeling:prelabel:<task_id>`，连接与读取超时 `3s`），`errors` 与 `preview` 各自截断为最多 `20` 条；读取 Redis 失败或未命中时自动回退至 `django_celery_results.TaskResult`，并通过 `source` 字段标明来源（`redis` / `django-db`）。
- **`dry_run` 预览与项目隔离**：支持不落库预览（返回 `predictions`、`would_create`、`filtered_out`）；提交限项目管理员，状态查询限项目成员，任务不存在或跨项目访问统一返回 `404`。

---

## 2. 模块改动清单

| 文件路径 | 类型 | 职责说明 |
| :--- | :--- | :--- |
| `backend/auto_labeling/celery_tasks.py` | 新增 | Celery 任务 `auto_labeling.prelabel_examples`（`prelabel_examples_task`），及 `resolve_task_type`、`get_candidate_labels` 等辅助函数 |
| `backend/auto_labeling/pipeline/llm_client.py` | 新增 | `LLMClient`（`mock` / `openai`）、URL 归一化、重试与 `Retry-After` 解析、JSON 提取、`align_span_offsets` |
| `backend/auto_labeling/pipeline/progress.py` | 新增 | Redis 进度读写封装（`init_progress` / `save_progress` / `get_progress`）、截断限制及 `django-db` 降级 |
| `backend/auto_labeling/serializers.py` | 修改 | 新增 `PrelabelSubmitSerializer`，保留原有 `AutoLabelingConfigSerializer` |
| `backend/auto_labeling/views.py` | 修改 | 新增 `PrelabelSubmitAPI` 与 `PrelabelStatusAPI`，负责参数/权限校验、入队容错与跨项目隔离 |
| `backend/auto_labeling/urls.py` | 修改 | 注册 `auto-labeling/prelabel` 与 `auto-labeling/prelabel/<str:task_id>` 路由 |
| `backend/auto_labeling/tests/test_prelabel.py` | 新增 | 预标注核心逻辑、降级、重试、`dry_run` 与接口权限/隔离单元测试 |
| `backend/config/settings/base.py` | 修改 | Redis 与 LLM 预标注相关 Django Settings 配置 |
| `docker-compose.local.yml` | 修改 | 本地联调基础设施（PostgreSQL 15、RabbitMQ 3、Redis 7） |
| `backend/pyproject.toml` / `backend/poetry.lock` | 修改 / 新增 | 显式声明 `redis (==8.2.1)` 并锁定依赖版本 |

对应核心提交记录（`feat/enterprise-upgrade`）：
- `fb130f3a`：`wip: add redis and llm settings for async pre-labeling`
- `acf6b5c8`：`feat(auto_labeling): add async LLM pre-labeling with celery, retries, preview, and tests`（7 files, +1063 / -1）
- `49e61dda`：`chore: add local docker-compose for postgres, rabbitmq, and redis`（1 file, +20）
- `42b279a1`：`chore(deps): declare redis and commit poetry.lock for reproducible builds`（2 files, +4415）

---

## 3. 环境复现与本地启动

### 3.1 基础依赖版本

已在本地验证通过的依赖基线（`poetry.lock` 的 `lock-version` 为 `2.1`，建议搭配 Poetry 2.x）：

- Python：`3.12`
- Poetry：`2.5.3`
- 核心锁定依赖：`celery==5.7.0`、`django-celery-results==2.4.0`、`redis==8.2.1`、`requests==2.34.2`

### 3.2 启动本地中间件（Docker）

在仓库根目录执行：

```bash
docker compose -f docker-compose.local.yml up -d
```

`docker-compose.local.yml` 默认暴露的服务与端口：

| 服务 | 镜像 | 端口映射 | 默认参数 |
| :--- | :--- | :--- | :--- |
| PostgreSQL | `postgres:15` | `5432:5432` | `POSTGRES_DB=doccano`、`POSTGRES_USER=doccano`、`POSTGRES_PASSWORD=doccano_password` |
| RabbitMQ | `rabbitmq:3-management` | `5672:5672`、`15672:15672` | 默认 Broker 连接 `amqp://guest:**@127.0.0.1:5672//` |
| Redis | `redis:7` | `6379:6379` | 无默认密码 |

> **安全提示**：上述默认密码及未绑定 `127.0.0.1` 的端口映射仅适用于本地开发联调；在公共网络主机部署时，建议改为强密码并绑定 `127.0.0.1` 监听。

### 3.3 安装 Python 依赖并初始化数据库

在 `backend/` 目录下操作（若已使用 Conda 激活 Python 3.12 环境，通常可先设置 `poetry config virtualenvs.create false --local` 以避免 Poetry 额外嵌套创建虚拟环境）：

```bash
cd backend
poetry check --lock
poetry install --no-root
python manage.py migrate
python manage.py createsuperuser
```

### 3.4 Django Settings 配置项与默认值

以下为 `llm_client.py` 与 `progress.py` 中实际读取的配置项及代码内 `getattr` 兜底默认值（若环境变量名在 `backend/config/settings/base.py` 中有额外映射，以 `base.py` 为准）：

| 配置项（Settings） | 代码兜底默认值 | 说明 |
| :--- | :--- | :--- |
| `REDIS_URL` | 无（必填） | `progress.py` 直接读取 `settings.REDIS_URL` 初始化连接池（连接/读写超时 `3s`） |
| `LLM_PROVIDER` | `"mock"` | `mock` 或 `openai`（大小写不敏感，其他值抛出 `LLMClientError`） |
| `LLM_API_KEY` | `""` | `openai` 模式必填，为空时抛出 `LLMClientError`；请仅通过本地会话或受忽略环境注入，勿写入 Git |
| `LLM_BASE_URL` | `"https://api.deepseek.com"` | 支持根地址、`.../v1` 或完整 `.../chat/completions`，自动由 `build_chat_completions_url` 归一化 |
| `LLM_MODEL` | `"deepseek-chat"` | 请求体 `model` 字段 |
| `LLM_PRELABEL_TIMEOUT` | `30` | 单次 HTTP 请求超时秒数 |
| `LLM_PRELABEL_MAX_RETRIES` | `2` | 最大重试次数（下限 `0`，即总尝试上限 `max_retries + 1` 次） |
| `LLM_PRELABEL_RETRY_BACKOFF` | `1.0` | 指数退避基数秒数（下限 `0.0`，退避与 `Retry-After` 均受 `MAX_RETRY_DELAY = 10.0s` 封顶） |
| `LLM_PRELABEL_PROGRESS_TTL` | `86400` | Redis 进度键过期时间（秒），默认 24 小时 |

其他硬编码常量：
- `llm_client.py`：`RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}`、`MAX_RETRY_DELAY = 10.0`
- `progress.py`：`KEY_PREFIX = "auto_labeling:prelabel:"`、`MAX_ERROR_SAMPLES = 20`、`MAX_PREVIEW_SAMPLES = 20`

`mock` 模式行为说明（用于无密钥本地联调）：
- `Category`：优先匹配文本中包含的候选标签名，未命中时按 `zlib.crc32(text)` 确定性选取（`single_class=True` 返回 1 个，否则最多 2 个）。
- `Span`：使用正则提取前 2 个连续中文片段（2–4 字）或英文词（长度 ≥ 3），按 `zlib.crc32(token)` 分配候选标签后经过 `align_span_offsets` 对齐。
- `Text`：返回 `[MOCK] <原文前 80 字>`。

### 3.5 启动 Web 服务与 Celery Worker

需要两个终端（均位于 `backend/` 目录并已激活 Python 3.12 环境）：

**终端 1 — Django API 服务**

```bash
python manage.py runserver
```

**终端 2 — Celery Worker（`mock` 模式，Windows CMD 示例）**

```bat
set LLM_PROVIDER=mock
set LLM_API_KEY=
celery -A config worker -l info --pool=solo
```

> **提示**：Linux/macOS 可省略 `--pool=solo`；Windows 环境下通常需保留 `--pool=solo`。Worker 启动日志中 `[tasks]` 下出现 `auto_labeling.prelabel_examples` 且显示 `ready.` 即代表就绪。切换 `LLM_PROVIDER` 或清空 `LLM_API_KEY` 后，需重启 Worker 进程以刷新继承的环境变量。

---

## 4. 接口文档

`backend/auto_labeling/urls.py` 注册了两个路由（按项目前缀 `/v1/projects/{project_id}/` 挂载）：

- `auto-labeling/prelabel`（`PrelabelSubmitAPI`，路由名：`auto_labeling_prelabel`）
- `auto-labeling/prelabel/<str:task_id>`（`PrelabelStatusAPI`，路由名：`auto_labeling_prelabel_status`）

### 4.1 提交异步预标注任务

- **路径**：`POST /v1/projects/{project_id}/auto-labeling/prelabel`
- **权限**：`IsAuthenticated & IsProjectAdmin`（仅项目管理员可提交）
- **请求体（JSON，对应 `PrelabelSubmitSerializer`）**：

| 字段 | 类型 | 必填 | 默认值 | 校验与说明 |
| :--- | :--- | :--- | :--- | :--- |
| `example_ids` | `integer[]` | 否 | — | 指定待标注样本 ID 列表（元素 `>= 1`、`allow_empty=False`、最多 `500` 条）。传入后仅按 `project.examples.filter(pk__in=example_ids).order_by("id")` 取交集，不再应用 `limit` |
| `task_type` | `string` | 否 | — | 可选值：`Category`、`Span`、`Text`（不传时由 `resolve_task_type` 按项目类型解析；联调已验证 `Category` 与 `Span`） |
| `skip_labeled` | `boolean` | 否 | `true` | 是否跳过已标注样本 |
| `limit` | `integer` | 否 | `100` | 未传入 `example_ids` 时按 `id` 升序截取样本数量上限，范围 `1`–`500` |
| `dry_run` | `boolean` | 否 | `false` | 为 `true` 时仅预测与预览，不写入标签表 |

请求示例（预览模式）：

```json
{
  "task_type": "Span",
  "skip_labeled": false,
  "limit": 10,
  "dry_run": true
}
```

- **成功响应（`HTTP 202 Accepted`）**：直接返回 `init_progress` 生成的完整 `initial_state` 对象：

```json
{
  "task_id": "c42d2e9d-3ea0-4e3b-b0c4-1c2d79a12fd2",
  "project_id": 2,
  "task_type": "Span",
  "provider": "openai",
  "model": "deepseek-chat",
  "skip_labeled": false,
  "dry_run": true,
  "status": "PENDING",
  "total": 2,
  "processed": 0,
  "succeeded": 0,
  "skipped": 0,
  "failed": 0,
  "created_labels": 0,
  "progress": 0.0,
  "errors": [],
  "preview": [],
  "started_at": null,
  "updated_at": "2026-12-29T04:48:53.000000+00:00",
  "finished_at": null
}
```

- **错误响应状态码**：

| 状态码 | 触发条件 | 响应示例 / 说明 |
| :--- | :--- | :--- |
| `400 Bad Request` | 序列化参数校验失败 | DRF 字段错误详情 |
| `400 Bad Request` | 非文本项目 | `{"detail": "当前异步 LLM 预标注仅支持文本项目。"}` |
| `400 Bad Request` | `task_type` 与项目不兼容 | `{"detail": "<resolve_task_type 错误信息>"}` |
| `400 Bad Request` | `Category` / `Span` 项目未配置候选标签类型 | `{"detail": "请先在项目中配置 {task_type} 标签类型后再发起预标注。"}` |
| `400 Bad Request` | 过滤后无可处理样本 | `{"detail": "未找到可处理的样本。"}` |
| `401` / `403` | 未登录 / 非项目管理员 | DRF 认证与权限拒绝 |
| `404 Not Found` | 项目不存在 | `get_object_or_404(Project, pk=project_id)` |
| `503 Service Unavailable` | `apply_async` 入队异常 | 将状态置为 `FAILURE` 并写入进度后返回 `{"detail": "异步任务入队失败，请检查 RabbitMQ 与 Celery Worker 状态。"}` |

### 4.2 查询任务状态与结果

- **路径**：`GET /v1/projects/{project_id}/auto-labeling/prelabel/{task_id}`
- **权限**：`IsAuthenticated & IsProjectMember`（项目成员可查询）
- **数据来源**：优先读取 Redis `auto_labeling:prelabel:<task_id>`（返回 `"source": "redis"`）；Redis 异常或未命中时回退至 `django_celery_results.TaskResult`（返回 `"source": "django-db"`）。若 `record.result` 非 JSON 对象，会包装为 `{"raw_result": "...", "task_id": "...", "status": "...", "source": "django-db"}`（因缺少 `project_id`，会被视图层跨项目校验拦截为 `404`）。
- **状态码**：
  - `200 OK`：任务存在且 `int(data.get("project_id", -1)) == int(project_id)`。
  - `401` / `403`：未登录 / 非项目成员。
  - `404 Not Found`：任务不存在，或所属 `project_id` 与路径参数不匹配，统一返回 `{"detail": "未找到对应的预标注任务。"}`（避免跨项目探测）。
- **响应字段说明**：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `task_id` | `string` | Celery 任务 UUID |
| `project_id` | `integer` | 所属项目 ID |
| `task_type` | `string` | `Category` / `Span` / `Text` |
| `provider` | `string` | 执行提供方（`mock` / `openai`） |
| `model` | `string` | 模型名称（如 `deepseek-chat`） |
| `skip_labeled` / `dry_run` | `boolean` | 任务运行开关 |
| `status` | `string` | 任务状态（如 `PENDING`、`SUCCESS`、`FAILURE` 等） |
| `total` / `processed` / `succeeded` / `skipped` / `failed` | `integer` | 样本统计计数 |
| `created_labels` | `integer` | 实际创建或 `dry_run` 预计创建的标签总数 |
| `progress` | `float` | 进度百分比（`total <= 0` 或完成时为 `100.0`，保留 1 位小数） |
| `errors` | `array` | 错误明细列表（最多保留 `MAX_ERROR_SAMPLES = 20` 条） |
| `preview` | `array` | 预览列表（最多保留 `MAX_PREVIEW_SAMPLES = 20` 条），单项含 `example_id`、`text_excerpt`、`predictions`、`would_create`、`filtered_out` |
| `source` | `string` | 状态读取来源：`"redis"` 或 `"django-db"` |
| `started_at` / `updated_at` / `finished_at` | `string \| null` | UTC ISO-8601 时间戳 |

- **实测 `Span` `dry_run` 预览片段**（`provider=openai`、`model=deepseek-chat`，Worker 耗时约 `1.22s`，2 条样本提取 8 个标签且数据库前后 `Span` 记录数均为 `0`）：

```json
{
  "example_id": 4,
  "text_excerpt": "张三在西安的西安电子科技大学学习，后来又去了西安。",
  "would_create": [
    { "label": "PER", "start_offset": 0, "end_offset": 2, "text": "张三" },
    { "label": "LOC", "start_offset": 3, "end_offset": 5, "text": "西安" },
    { "label": "ORG", "start_offset": 6, "end_offset": 14, "text": "西安电子科技大学" },
    { "label": "LOC", "start_offset": 22, "end_offset": 24, "text": "西安" }
  ],
  "filtered_out": 0
}
```

> 全部偏移切片与原文一致且区间无重叠，长词优先策略正确区分了独立出现的 `西安` 与 `西安电子科技大学`。

---

## 5. 测试与联调数据清理

### 5.1 运行单元测试

在 `backend/` 目录下运行：

```bash
python manage.py test auto_labeling
```

- 最近一次本地结果：`Ran 32 tests in 2.515s`，`OK`。
- **预期日志与警告**：
  - `staticfiles.W004` / `No directory at: .../backend/staticfiles/`：未构建前端静态资源时会出现，不影响后端单测。
  - `读取 Redis 预标注进度失败 task_id=t-db-only: down`：Redis 故障回退 `django-db` 测试用例的预期日志。
  - `SSLError` / `HTTP 429` 重试日志：重试与退避测试用例的预期日志。
  - 测试末尾会输出 `Generating XML reports...`，提交 Git 前注意避免误添加未忽略的报告文件。

### 5.2 清理本地联调数据（可选）

如需保留账号和表结构、仅清空测试项目与任务记录，可在 `backend/` 目录先查看再按项目名与 ID 定向清理：

```bash
python manage.py shell -c "from projects.models import Project; from django_celery_results.models import TaskResult; from auto_labeling.pipeline.progress import KEY_PREFIX, get_redis_client; print('PROJECTS:', [(p.id, p.name, p.project_type, p.examples.count()) for p in Project.objects.all().order_by('id')]); print('TASKS:', TaskResult.objects.count()); r = get_redis_client(); print('REDIS_KEYS:', sum(1 for _ in r.scan_iter(f'{KEY_PREFIX}*')))"
```

也可以登录 `http://127.0.0.1:8000/admin/` 在 **Projects** 和 **Django Celery Results → Task results** 中手动勾选删除；Redis 键默认 24 小时 TTL 自动过期。

---

## 6. 注意事项

- 请勿将真实 `LLM_API_KEY` 或 `.env` 文件提交到仓库；用 `grep` 扫描 `sk-` 时注意 `task-` 等测试 ID 子串可能产生误命中。
- `parse_retry_after` 目前仅解析数值型秒数 `Retry-After`；若上游返回 HTTP-date 格式响应头，会自动回退至指数退避。
- `backend/poetry.lock` 的 `lock-version` 为 `2.1`，建议复现时对齐 Poetry `2.5.3` 与 Python `3.12`。
- 若 PyCharm 未安装 `celery-types` 等类型存根，可能对 `test_prelabel.py` 中的 `apply_async` mock、`APITestCase.client.force_authenticate`、`resp.data` 等产生静态误报，以 `python manage.py test auto_labeling` 实际结果为准。
