# 🧠旅游智能知识库

基于 RAG（检索增强生成）的旅游行业智能知识库系统，支持文档导入、向量检索与多轮对话问答。

## ✨ 功能特性

- **内容导入**：支持 Markdown / PDF 文档导入，自动完成分块、元数据提取、向量化入库
- **智能问答**：支持单轮/多轮对话、流式输出（SSE），回答可追溯引用来源
- **多维检索**：按城市、内容类型等维度过滤，结合 HyDE + 向量搜索 + Rerank + RRF 融合排序
- **任务追踪**：导入任务异步执行，支持实时状态查询
- **历史管理**：基于 MongoDB 的对话历史记录，支持按会话查看与清除

## 🏗️ 技术架构

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│   前端页面    │────▶│  FastAPI 服务  │────▶│  LangGraph   │
│  chat/import │◀────│  8000/8001   │◀────│  工作流引擎   │
└─────────────┘     └──────┬───────┘     └──────────────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
    ┌──────────┐    ┌──────────┐    ┌──────────┐
    │  Milvus  │    │ MongoDB  │    │  MinIO   │
    │ 向量数据库 │    │ 历史记录  │    │ 对象存储  │
    └──────────┘    └──────────┘    └──────────┘
```

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| Web 框架 | FastAPI + Uvicorn | 导入服务 8000 / 查询服务 8001 |
| 工作流引擎 | LangGraph | 图编排导入/查询流程节点 |
| 向量数据库 | Milvus | 标量过滤 + 余弦相似度检索 |
| 嵌入模型 | BGE-M3 | 本地部署，支持 GPU 加速 |
| 重排序 | BGE-Reranker-Large | 检索结果精排 |
| LLM | OpenAI 兼容接口 | 默认对接阿里云 DashScope |
| 文档解析 | MinerU | PDF → Markdown 转换 |
| 对象存储 | MinIO | 图片等资源存储 |
| 历史记录 | MongoDB | 对话会话持久化 |

## 📁 项目结构

```
travel_brain/
├── api/                        # FastAPI 路由层
│   ├── import_router.py        # 导入服务（端口 8000）
│   └── query_router.py         # 查询服务（端口 8001）
├── core/                       # 核心配置
│   ├── deps.py                 # 依赖注入
│   └── paths.py                # 路径管理
├── processor/                  # LangGraph 工作流
│   ├── import_process/         # 导入流程
│   │   └── nodes/              # 分块、元数据提取、嵌入、入库等节点
│   └── query_process/          # 查询流程
│       └── nodes/              # HyDE、向量搜索、Rerank、RRF、输出等节点
├── services/                   # 业务服务层
├── schema/                     # 数据模型定义
├── utils/                      # 工具类
├── front/                      # 前端页面
│   ├── chat.html               # 聊天页
│   └── import.html             # 导入页
├── data/tourism/               # 旅游知识数据
│   ├── 景点攻略/               # 6 座城市景点推荐
│   ├── 线路推荐/               # 6 座城市线路推荐
│   ├── 酒店信息/               # 6 座城市住宿推荐
│   ├── 美食推荐/               # 6 座城市美食推荐
│   └── 交通指南/               # 6 座城市交通指南
├── prompt/                     # Prompt 模板
├── test/                       # 测试脚本
├── batch_import.py             # 批量导入脚本
├── .env                        # 环境变量配置
└── requirements.txt            # Python 依赖
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- CUDA 12.8（GPU 加速可选）
- Milvus / MongoDB / MinIO 服务

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

复制并编辑 `.env` 文件，配置以下关键项：

```env
# LLM 接口
OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_DEFAULT_MODEL=qwen-flash

# 模型路径（按实际路径修改）
BGE_M3_PATH=E:\ai_models\modelscope_cache\models\models\BAAI--bge-m3\snapshots\master
BGE_RERANKER_LARGE=E:\ai_models\modelscope_cache\models\BAAI--bge-reranker-large\snapshots\master

# 服务地址
MILVUS_URL=http://192.168.10.170:19530
MONGO_URL=mongodb://192.168.10.170:27017
MINIO_ENDPOINT=192.168.10.170:9000
```

### 4. 数据导入

```bash
# 批量导入 data/tourism/ 下所有文档
python batch_import.py
```

### 5. 启动服务

```bash
# 启动导入服务（端口 8000）
python api/import_router.py

# 启动查询服务（端口 8001）
python api/query_router.py
```

### 6. 访问页面

- 聊天页：http://127.0.0.1:8001/chat
- 导入页：http://127.0.0.1:8000/import

## 📡 API 接口

### 导入服务（8000）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/upload` | 上传文件并启动导入 |
| GET | `/status/{task_id}` | 查询导入任务状态 |

### 查询服务（8001）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/query` | 提交查询（支持流式/非流式） |
| GET | `/stream/{task_id}` | SSE 流式获取回答 |
| GET | `/history/{session_id}` | 获取对话历史 |
| DELETE | `/history/{session_id}` | 清除对话历史 |

## 📊 数据覆盖

覆盖 **6 座城市** × **5 个类别**，共 30 篇知识文档：

| 城市 | 景点攻略 | 线路推荐 | 酒店信息 | 美食推荐 | 交通指南 |
|------|:-------:|:-------:|:-------:|:-------:|:-------:|
| 三亚 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 云南 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 厦门 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 张家界 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 成都 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 杭州 | ✅ | ✅ | ✅ | ✅ | ✅ |

## 📝 后续规划

- [ ] 后台管理与知识库管理页面
- [ ] 文档增量更新
- [ ] 权限控制与多租户支持
- [ ] 行程规划与智能推荐
- [ ] 视频检索（基于字幕/时间轴定位）
- [ ] 多模态检索（图片 + 实拍联合检索）
