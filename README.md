# AI 课程笔记自动出题网站

一个基于大语言模型的课程复习自测工具。粘贴课程笔记后，应用默认通过本机 Ollama 生成带解析的选择题，也可配置其他 OpenAI 兼容服务；应用提供在线答题、自动判分、错题记录和学情可视化。

## 核心功能

- 粘贴课程笔记，生成中文单选题或多选题及解析。
- 按学科、年级和题型组织练习。
- 在线答题并查看判分与解析。
- 可对题目提交「答案可能错误」或「解析不清楚」反馈。
- 将错题保存到本地 SQLite 数据库，支持按学科和知识点查看、重练。
- 使用 Plotly 展示学科与知识点分布。

## 技术栈与支持范围

- Python + Streamlit：应用界面与运行入口。
- OpenAI 兼容接口：默认连接本机 Ollama 的 `http://localhost:11434/v1`，默认模型为 `qwen2.5:7b`；也可通过环境变量改为其他兼容服务。
- OpenAI Python 客户端：用于调用 Ollama 或配置的兼容接口。
- SQLite：错题数据保存在本机的 `wrong_questions.db`。
- Pandas、Plotly：数据处理与图表。

## 环境要求

- Python 3.10 或更高版本。
- 默认配置需要本机安装 Ollama，并准备 `qwen2.5:7b` 模型；使用其他兼容接口时无需本机 Ollama。
- 曾验证的开发环境版本记录：Python 3.15.2、Streamlit 1.67.0、OpenAI 3.49.0、Pandas 3.1.1、Plotly 7.1.0。`requirements.txt` 仅列依赖名称、未锁定版本；这些记录不表示依赖文件已固定版本，也不构成兼容性范围。

## 安装与启动

在项目根目录打开终端，按顺序执行：

1. 安装 Python 依赖：

   ```bash
   python -m pip install -r requirements.txt
   ```

2. 默认使用本机 Ollama。安装 Ollama 后拉取模型并启动服务（安装说明见 [ollama.com/download](https://ollama.com/download)）：

   ```bash
   ollama pull qwen2.5:7b
   ollama serve
   ```

   保持 Ollama 服务运行。首次拉取模型需要联网。若改用其他兼容接口，可跳过此步并按下方环境变量配置。

3. （可选）复制 `.env.example` 为 `.env`，修改模型配置；具体变量见「模型服务配置」。PowerShell 可运行 `Copy-Item .env.example .env`，macOS/Linux 可运行 `cp .env.example .env`。然后在另一个终端启动应用：

   ```bash
   streamlit run app.py
   ```

   浏览器打开 `http://localhost:8501`。如果提示无法连接 Ollama，请确认服务已启动且默认地址可访问。

## 模型服务配置

应用启动时会从项目根目录的 `.env` 读取配置；操作系统中已设置的环境变量优先于 `.env`。不创建 `.env` 时使用本机 Ollama 默认值。

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `QUIZ_MODEL_BASE_URL` | `http://localhost:11434/v1` | OpenAI 兼容 API 的 Base URL |
| `QUIZ_MODEL_NAME` | `qwen2.5:7b` | 请求使用的模型名称 |
| `QUIZ_MODEL_API_KEY` | `ollama` | API Key；本机 Ollama 通常不校验，可保留默认值 |

`.env.example` 只包含示例值。使用自定义服务时，将它复制为 `.env`，再填写服务地址、模型名和真实 API Key；不要把真实密钥写入 `.env.example` 或提交 `.env`。例如：

```dotenv
QUIZ_MODEL_BASE_URL=https://api.example.com/v1
QUIZ_MODEL_NAME=your-model-name
QUIZ_MODEL_API_KEY=replace-with-your-key
```

自定义地址需提供 OpenAI 兼容的聊天补全接口。应用会跳过仅适用于 Ollama 的 `/api/tags` 预检，并由模型请求本身报告连接或认证错误。

## 使用方法

粘贴不超过 800 字的课程笔记，选择学科、年级和题型，点击「生成题目」。提交答案后查看判分和解析；错题会写入本地数据库。侧边栏提供错题重练和学情查看等操作。

## 测试

在项目根目录运行不依赖模型服务的逻辑回归测试：

```bash
python -m unittest discover -s tests -v
```

测试会使用临时 SQLite 数据库验证单选/多选判分、模型配置、输出解析、错误提示和反馈/错题数据读写，不会调用 Ollama 或修改项目运行数据库。

端到端运行记录模板见 [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md)。按实际情况填写环境、运行结果和证据；未执行的用例应标注原因。

## 已知限制

- 模型服务须兼容 OpenAI 聊天补全 API；目前验证基线为本机 Ollama 与 `qwen2.5:7b`。第三方云端兼容服务及其 API、模型版本尚未验证，其他服务的特定认证或参数扩展不在应用配置范围内。
- 笔记输入上限为 800 字，题目质量和输出完整度受所用模型影响。
- 默认 Ollama 配置需要服务运行，首次使用还需下载模型。
- 错题和反馈数据保存在运行目录下的 `wrong_questions.db`，反馈写入独立的 `question_feedback` 表；侧边栏可查看反馈总数和最近 10 条（题目、类型、时间），目前不提供导出功能，数据不会自动同步或备份。

## 三不原则

1. 不接入云端账号系统，数据保存在本地 SQLite。
2. 模型配置默认使用本机 Ollama；可由使用者通过环境变量指定 OpenAI 兼容服务，项目不内置或代付云端 API。
3. 不开发复杂后台管理页面，保持 Streamlit 轻量交互。

## 项目结构

```text
.
├── app.py                 # Streamlit 应用与主要业务逻辑
├── requirements.txt       # Python 依赖
├── .env.example           # 模型配置示例（不含真实密钥）
├── schema.json            # 项目数据/结构说明
├── PROGRESS.md            # 工程进度与复盘
├── WEEK_02_RECOVERY.md    # 阶段恢复记录
├── tests/
│   └── test_app_logic.py  # 自动化测试
├── README.md              # 项目说明与启动指南
├── LICENSE                # MIT 许可证
├── .gitignore             # Git 忽略规则
└── wrong_questions.db     # 运行时创建的本地错题数据库（已忽略，不纳入仓库）
```
