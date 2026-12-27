# 端到端验收记录

> 使用说明：每次正式验收复制一份记录，填写真实环境、操作和结果。尚未执行的项目写“未执行”及原因；失败项目保留失败现象和后续处理，不要把预期结果写成实际结果。

## 验收信息

- 验收日期：2026年12月27日
- 验收人：黄心瑜
- 验收类型：本人端到端运行
- 仓库版本（提交号）：当前基线为 `52d57e3`；正式验收前在仓库终端运行 `git rev-parse --short HEAD`

## 本人运行环境

- 操作系统与版本：Windows 10 Home China
- Python 版本：Python 3.15.2
- 依赖安装：python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama serve
streamlit run app.py
- 已检测依赖版本：Streamlit 1.67.0、OpenAI 3.49.0、Pandas 3.1.1、Plotly 7.1.0、python-dotenv 1.2.5
- 模型服务：Ollama 命令行客户端 0.40.26；Ollama 服务端口
- 模型名称/版本：`ollama list` ；README 默认模型为 `qwen2.5:7b`
- 模型服务连接状态： `http://localhost:11434`
- 启动命令：`streamlit run app.py`
- 应用访问地址： `http://localhost:11434/v1`

## 本人端到端用例

| 编号 | 操作与输入 | 预期结果 | 实际结果 | 状态 | 证据 |
|---|---|---|---|---|---|
| E2E-01 | 输入一段不超过 800 字的自拟课程笔记，选择学科、年级和单选题，点击生成 | 显示题目、选项和解析 | 通过 | 执行 | `evidence/E2E01scoring.png` |
| E2E-02 | 对生成题目提交答案，观察判分；让至少一道题答错 | 显示作答结果、正确答案和解析；错题进入本地错题本 | 通过 | 执行 | `evidence/E2E02scoring.png` |
| E2E-03 | 打开错题本，查看并重练刚才的错题 | 错题信息可查看并能重新作答 | 通过 | 执行 | `evidence/E2E03review.png` |
| E2E-04 | 提交一道题的反馈，并查看反馈/学情区域 | 反馈被记录；统计区域显示数据或合理空状态 | 通过 | 执行 | `evidence/E2E04feedback.png` |


状态只填写：通过、失败、未执行。截图请放在 `docs/evidence/`

## 自动化逻辑测试

- 命令：`python -m unittest discover -s tests -v`
- 实际结果：本次运行 12 项测试，全部通过（`Ran 12 tests ... OK`）。

## 汇总与限制

- 通过用例：黄心瑜
- 失败用例：无
- 未执行用例及原因：无
- 发现的问题与处理：无
- 已知限制：真实模型生成质量受模型和输入影响不大

## 证据索引

docs/evidence/
