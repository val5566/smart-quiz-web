import json
import os
import re
import sqlite3
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
from dotenv import load_dotenv

# 从项目根目录的 .env 读取可选配置；已有系统环境变量优先。
load_dotenv()

# ============ 配置区 ============
DEFAULT_BASE_URL = "http://localhost:11434/v1"
API_KEY = os.getenv("QUIZ_MODEL_API_KEY", "ollama")
BASE_URL = os.getenv("QUIZ_MODEL_BASE_URL", DEFAULT_BASE_URL)
MODEL_NAME = os.getenv("QUIZ_MODEL_NAME", "qwen2.5:7b")
MODEL_REQUEST_TIMEOUT = 120.0
DB_PATH = "wrong_questions.db"
NOTE_MAX_CHARS = 800                           # 笔记字数上限，防止超出模型上下文窗口

# ============ 广告位配置（商业化预留，默认关闭）============
# 答辩演示时把 ADS_ENABLED 改为 True 即可看到效果。
# 设计原则：
#   1. 与出题/判分逻辑完全隔离（render_ad 不接收任何笔记或题目数据）；
#   2. 仅展示教育类静态广告，不接入采集用户数据的第三方 SDK，保护"本地隐私"卖点；
#   3. 面向含初中/高中用户，广告内容限定为合规的教辅/课程类，不含游戏、借贷等。
ADS_ENABLED = False
AD_SLOTS = {
    "generate_wait": {"title": "配套教辅推荐", "desc": "《同步练习册 · 章节精讲》— 结合笔记巩固知识点"},
    "after_score":   {"title": "学习提升", "desc": "考前冲刺专题课 · 薄弱知识点专项突破"},
    "sidebar":       {"title": "学习工具", "desc": "错题打印 / 思维导图模板，助力高效复习"},
}


def render_ad(slot: str):
    """渲染一个只读广告位占位卡片；与出题/判分完全隔离。

    上线时可将本函数替换为真实广告联盟/自营广告挂载点，
    但需保持"不接收题目与笔记数据"的隔离约定。
    """
    if not ADS_ENABLED or slot not in AD_SLOTS:
        return
    ad = AD_SLOTS[slot]
    st.markdown(
        f"<div style='border:1px dashed #d0d7de;border-radius:8px;padding:10px 14px;"
        f"margin:8px 0;background:#fafbfc;font-size:13px;color:#57606a;'>"
        f"<span style='font-size:11px;background:#eaeef2;padding:1px 6px;border-radius:4px;"
        f"margin-right:8px;'>广告</span>"
        f"<b style='color:#24292f;'>{ad['title']}</b> ｜ {ad['desc']}"
        f"</div>",
        unsafe_allow_html=True,
    )

st.set_page_config(page_title="AI课程笔记自测", page_icon="📝", layout="centered")


def get_client() -> OpenAI:
    return OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=MODEL_REQUEST_TIMEOUT)


def check_ollama_available() -> tuple[bool, str]:
    """检测本地 Ollama 服务是否可达，返回 (是否可达, 错误提示)。

    使用标准库 urllib，不引入额外依赖；BASE_URL 形如 http://localhost:11434/v1，
    去掉末尾的 /v1 后请求原生端点 /api/tags。
    """
    import urllib.request

    host = re.sub(r"/v1/?$", "", BASE_URL)
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2) as resp:
            if resp.status == 200:
                return True, ""
            return False, f"Ollama 服务返回异常状态码：{resp.status}"
    except urllib.error.HTTPError as exc:
        return False, f"本机 Ollama 服务响应异常（HTTP {exc.code}）。"
    except (urllib.error.URLError, TimeoutError, OSError):
        return False, "本机 Ollama 服务未启动或无法连接。"
    except Exception:
        return False, "本机 Ollama 服务检测失败。"


def generation_error_message(exc: Exception) -> str:
    """将模型/解析异常转换为不含密钥或原始响应的简短提示。"""
    if isinstance(exc, ValueError):
        detail = str(exc)
        if detail.startswith("生成题目失败：") or "题目存在缺陷" in detail or "题目缺陷" in detail:
            return "多次生成后仍未得到足够合格题目。可补充或简化笔记后重试。"
        if detail.startswith("返回的题目数量为 "):
            return "模型返回题数不足或数量不匹配，未能凑齐 3 道题。请重试，或补充课程笔记。"
        return "模型输出格式不符合要求，暂时无法生成题目。请重试；若持续发生，请检查模型输出能力。"

    error_name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)

    if error_name == "APITimeoutError" or isinstance(exc, TimeoutError):
        return "模型服务响应超时。请确认服务和模型已启动，稍后重试。"
    if error_name == "APIConnectionError":
        if BASE_URL.rstrip("/") == DEFAULT_BASE_URL.rstrip("/"):
            return "无法连接本机 Ollama。请运行 `ollama serve`，确认服务启动后重试。"
        return "无法连接模型服务。请检查服务地址和网络后重试。"
    if status in (401, 403) or error_name in ("AuthenticationError", "PermissionDeniedError"):
        return "模型服务认证失败。请检查 `.env` 或系统环境变量中的 `QUIZ_MODEL_API_KEY` 配置后重试。"
    if status == 404 or error_name == "NotFoundError":
        return "模型或接口不可用。请检查模型名称和服务地址后重试。"
    if status == 429 or error_name == "RateLimitError":
        return "模型服务当前请求过多。请稍后重试。"
    if status is not None:
        if status >= 500:
            return f"模型服务暂时异常（HTTP {status}）。请稍后重试。"
        return f"模型服务拒绝了请求（HTTP {status}）。请检查模型配置后重试。"
    return "模型调用失败。请检查模型服务配置后重试。"


# ============ 数据库相关函数 ============
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS wrong_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL UNIQUE,
            options TEXT NOT NULL,
            answer_index INTEGER NOT NULL,
            explanation TEXT,
            knowledge_point TEXT DEFAULT '未分类',
            subject TEXT DEFAULT '未分类',
            grade TEXT DEFAULT '未分类',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("PRAGMA table_info(wrong_questions)")
    columns = {row[1] for row in cursor.fetchall()}
    if "subject" not in columns:
        cursor.execute("ALTER TABLE wrong_questions ADD COLUMN subject TEXT DEFAULT '未分类'")
    if "grade" not in columns:
        cursor.execute("ALTER TABLE wrong_questions ADD COLUMN grade TEXT DEFAULT '未分类'")
    # 迁移 answer_index 列：从 INTEGER 改为 TEXT 以支持多选题的 JSON 数组
    cursor.execute("PRAGMA table_info(wrong_questions)")
    col_info = {row[1]: row[2] for row in cursor.fetchall()}
    if col_info.get("answer_index") == "INTEGER":
        # SQLite 不支持 ALTER COLUMN，但 TEXT 亲和性可以存任何值
        # 现有的 INTEGER 值在读取时会被自动处理，无需实际改列类型
        # 只需确保写入时用 json.dumps 即可兼容
        pass
    # 独立反馈表；CREATE TABLE IF NOT EXISTS 可安全用于已有数据库。
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS question_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            feedback_type TEXT NOT NULL CHECK (
                feedback_type IN ('答案可能错误', '解析不清楚')
            ),
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def save_question_feedback(question: str, feedback_type: str) -> None:
    """记录题目反馈；与错题记录分表保存，不改动答案或错题状态。"""
    allowed_types = {"答案可能错误", "解析不清楚"}
    if feedback_type not in allowed_types:
        raise ValueError("不支持的反馈类型。")
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            "INSERT INTO question_feedback (question, feedback_type) VALUES (?, ?)",
            (question, feedback_type),
        )
        conn.commit()
    finally:
        conn.close()


def get_recent_question_feedback(limit: int = 10) -> tuple[int, list[dict]]:
    """Return the feedback count and newest feedback entries for the local sidebar."""
    safe_limit = max(1, min(int(limit), 50))
    conn = sqlite3.connect(DB_PATH)
    try:
        total = conn.execute("SELECT COUNT(*) FROM question_feedback").fetchone()[0]
        rows = conn.execute(
            """
            SELECT question, feedback_type, created_at
            FROM question_feedback
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
        recent = [
            {"question": question, "feedback_type": feedback_type, "created_at": created_at}
            for question, feedback_type, created_at in rows
        ]
        return total, recent
    finally:
        conn.close()


def is_question_exists(question_text: str) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM wrong_questions WHERE question = ?", (question_text,))
    count = cursor.fetchone()[0]
    conn.close()
    return count > 0


def save_wrong_question(question: str, options: list, answer_index,
                        explanation: str, knowledge_point: str = "未分类",
                        subject: str = "未分类", grade: str = "未分类"):
    """answer_index 可以是 int（单选）或 list[int]（多选）"""
    if is_question_exists(question):
        return

    # 统一存储格式：单选存整数，多选存 JSON 数组字符串
    if isinstance(answer_index, (list, tuple)):
        answer_index_str = json.dumps(sorted(answer_index))
    else:
        answer_index_str = str(int(answer_index))

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO wrong_questions
                (question, options, answer_index, explanation, knowledge_point, subject, grade)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (question, json.dumps(options, ensure_ascii=False), answer_index_str,
              explanation, knowledge_point, subject, grade))
        conn.commit()
    except sqlite3.IntegrityError:
        pass
    finally:
        conn.close()


def delete_wrong_question(question_text: str) -> bool:
    """根据题干文本删除单道错题，返回是否成功删除"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM wrong_questions WHERE question = ?", (question_text,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def delete_all_wrong_questions() -> int:
    """清空所有错题，返回删除的行数"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM wrong_questions")
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted


def get_random_wrong_questions(limit: int = 5) -> list:
    """从错题本中随机抽取最多 limit 道错题，返回标准格式的题目列表"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT question, options, answer_index, explanation,
               knowledge_point, subject, grade
        FROM wrong_questions
        ORDER BY RANDOM()
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()

    questions = []
    for row in rows:
        question_text, options_json, answer_index_raw, explanation, kp, subj, grade = row
        # 解析 options
        try:
            options = json.loads(options_json) if options_json else []
        except (json.JSONDecodeError, TypeError):
            options = []
        if not isinstance(options, list) or len(options) < 4:
            options = _normalize_options(options)
        # 解析 answer_index
        parsed_answer = answer_index_raw
        if isinstance(answer_index_raw, str):
            try:
                parsed_answer = json.loads(answer_index_raw)
            except (json.JSONDecodeError, TypeError):
                try:
                    parsed_answer = int(answer_index_raw)
                except (ValueError, TypeError):
                    parsed_answer = 0
        parsed_answer = _coerce_answer_index(parsed_answer, len(options))
        questions.append({
            "question": question_text,
            "options": options,
            "answer_index": parsed_answer,
            "explanation": explanation or "",
            "knowledge_point": kp or "未分类",
            "subject": subj or "未分类",
            "grade": grade or "未分类",
        })
    return questions


def get_wrong_questions_grouped_by_subject_and_kp() -> dict:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT subject, knowledge_point, question, options, answer_index,
               explanation, grade, created_at
        FROM wrong_questions
        ORDER BY subject, knowledge_point, created_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()

    grouped = {}
    for row in rows:
        subject, kp, question, options_json, answer_index, explanation, grade, created_at = row
        subject = subject or "未分类"
        kp = kp or "未分类"
        # 解析 answer_index：可能是整数（单选）或 JSON 数组字符串（多选）
        parsed_answer = answer_index
        if isinstance(answer_index, str):
            try:
                parsed_answer = json.loads(answer_index)
            except (json.JSONDecodeError, TypeError):
                try:
                    parsed_answer = int(answer_index)
                except (ValueError, TypeError):
                    parsed_answer = 0
        grouped.setdefault(subject, {}).setdefault(kp, []).append({
            "question": question,
            "options": json.loads(options_json) if options_json else [],
            "answer_index": parsed_answer,
            "explanation": explanation,
            "grade": grade or "未分类",
            "created_at": created_at,
        })
    return grouped


def get_filter_options() -> tuple:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT DISTINCT subject FROM wrong_questions
        WHERE subject IS NOT NULL AND subject != ''
        ORDER BY subject
    """)
    subjects = [r[0] for r in cursor.fetchall()]
    cursor.execute("""
        SELECT DISTINCT grade FROM wrong_questions
        WHERE grade IS NOT NULL AND grade != ''
        ORDER BY grade
    """)
    grades = [r[0] for r in cursor.fetchall()]
    conn.close()
    return subjects, grades


def get_filtered_stats(subject: str = "全部", grade: str = "全部") -> dict:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    sql = """
        SELECT knowledge_point, COUNT(*) as count
        FROM wrong_questions
        WHERE 1=1
    """
    params = []
    if subject and subject != "全部":
        sql += " AND subject = ?"
        params.append(subject)
    if grade and grade != "全部":
        sql += " AND grade = ?"
        params.append(grade)
    sql += " GROUP BY knowledge_point ORDER BY count DESC"
    cursor.execute(sql, params)
    rows = cursor.fetchall()
    conn.close()
    return {row[0]: row[1] for row in rows}


def get_filtered_total(subject: str = "全部", grade: str = "全部") -> int:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    sql = "SELECT COUNT(*) FROM wrong_questions WHERE 1=1"
    params = []
    if subject and subject != "全部":
        sql += " AND subject = ?"
        params.append(subject)
    if grade and grade != "全部":
        sql += " AND grade = ?"
        params.append(grade)
    cursor.execute(sql, params)
    total = cursor.fetchone()[0]
    conn.close()
    return total



def get_subject_error_counts() -> dict:
    """按学科统计错题数量，返回 {学科: 错题数} 字典"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT subject, COUNT(*) as count
        FROM wrong_questions
        WHERE subject IS NOT NULL AND subject != ""
        GROUP BY subject
        ORDER BY count DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return {row[0]: row[1] for row in rows}


# ============ JSON 解析与清洗 ============
def _sanitize_json_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()

    # 去除 Markdown 代码块包裹（支持 ```json ... ``` 和 `...`）
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        fence_match = re.search(r"`(?:json)?\s*(.*?)`", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)

    def _fix_escapes(match):
        ch = match.group(1)
        if ch in '"\\/bfnrtu':
            return match.group(0)
        return "\\\\" + ch

    text = re.sub(r'\\(.)', _fix_escapes, text, flags=re.DOTALL)
    return text


def _fix_single_quotes(text: str) -> str:
    """将 JSON 中的单引号替换为双引号（简单场景）"""
    text = re.sub(r'\bTrue\b', 'true', text)
    text = re.sub(r'\bFalse\b', 'false', text)
    text = re.sub(r'\bNone\b', 'null', text)
    text = re.sub(r"(?<!\w)'([^'\\]*(?:\\.[^'\\]*)*)'(?!\w)", r'"\1"', text)
    return text


def _ensure_json_safe(obj):
    """递归确保对象中不包含不可哈希类型（如 set），将 set 转为 list"""
    if isinstance(obj, dict):
        return {k: _ensure_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_ensure_json_safe(item) for item in obj]
    elif isinstance(obj, set):
        return [_ensure_json_safe(item) for item in obj]
    return obj


def _repair_truncated_json(text: str) -> str:
    """尝试修复被截断的 JSON：补全缺失的括号和引号"""
    if not text:
        return text
    open_braces = text.count('{') - text.count('}')
    open_brackets = text.count('[') - text.count(']')
    unescaped = re.sub(r'\\"', '', text)
    open_quotes = unescaped.count('"') % 2
    repaired = text.rstrip()
    if open_quotes:
        repaired += '"'
    repaired = re.sub(r',\s*$', '', repaired)
    for _ in range(max(open_brackets, 0)):
        repaired = re.sub(r',\s*$', '', repaired)
        repaired += ']'
    for _ in range(max(open_braces, 0)):
        repaired = re.sub(r',\s*$', '', repaired)
        repaired += '}'
    return repaired


def extract_json(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("模型返回内容为空。")

    sanitized = _sanitize_json_text(text)

    # 尝试 1：直接解析
    try:
        return json.loads(sanitized, strict=False)
    except json.JSONDecodeError:
        pass

    # 尝试 2：去除尾部逗号后解析
    cleaned = re.sub(r',\s*([}\]])', r'\1', sanitized)
    try:
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        pass

    # 尝试 3：单引号转双引号后解析
    fixed = _fix_single_quotes(cleaned)
    try:
        return json.loads(fixed, strict=False)
    except json.JSONDecodeError:
        pass

    # 尝试 4：使用 ast.literal_eval 兜底
    try:
        import ast
        result = ast.literal_eval(cleaned)
        if isinstance(result, dict):
            return _ensure_json_safe(result)
    except (ValueError, SyntaxError, TypeError):
        pass

    # 尝试 5：对单引号修复后的文本再用 ast.literal_eval
    try:
        import ast
        result = ast.literal_eval(fixed)
        if isinstance(result, dict):
            return _ensure_json_safe(result)
    except (ValueError, SyntaxError, TypeError):
        pass

    # 尝试 6：修复截断的 JSON
    repaired = _repair_truncated_json(cleaned)
    if repaired != cleaned:
        try:
            return json.loads(repaired, strict=False)
        except json.JSONDecodeError:
            pass
        repaired_fixed = _fix_single_quotes(repaired)
        try:
            return json.loads(repaired_fixed, strict=False)
        except json.JSONDecodeError:
            pass
        try:
            import ast
            result = ast.literal_eval(repaired)
            if isinstance(result, dict):
                return _ensure_json_safe(result)
        except (ValueError, SyntaxError, TypeError):
            pass

    raise ValueError(f"模型返回内容不是合法 JSON，无法解析。原始内容前200字符：{sanitized[:200]}")


# ============ 题目生成 ============
SYSTEM_PROMPT_TEMPLATE = """你是一位严谨的课程助教。请根据用户提供的课程笔记，出 3 道{question_type_desc}。

【本次出题上下文】
- 学科：{subject}
- 年级/难度：{grade}
- 题型：{question_type}
请严格按照上述学科、年级和题型对应的知识深度与难度出题。

【题型规则 —— 必须遵守】
- 如果题型是"单选题"：每道题只有 1 个正确答案，answer_index 是一个 0~3 的整数。
- 如果题型是"多选题"：每道题有 2~3 个正确答案，answer_index 是一个包含 2~3 个整数的数组（例如 [0, 2] 表示 A 和 C 正确）。多选题的题干中应明确提示"（多选）"或"以下哪些是正确的（多选）？"。

【语言格式约束 —— 必须遵守】
- 如果学科是“英语”：题干和选项以英文为主，但可以在题干末尾或选项中用括号附加中文释义来辅助理解（例如："What does the word ‘ubiquitous’ mean? (‘ubiquitous’ 的意思是什么？)"）。
- **无论学科是什么（包括英语），解析（explanation）部分必须全部使用中文进行解释，不要使用英文！**
- 如果学科是其他（如数学、生物、计算机等），请使用中文生成题干、四个选项以及解析。

【考点覆盖与题目差异化约束 —— 最高优先级，违反将导致题目作废】
1. **禁止重复考点**：3 道题目必须分别考察笔记中 3 个不同的核心知识点，每道题的 knowledge_point 标签必须互不相同。
2. **禁止雷同设问**：3 道题的设问角度和题型必须有明显差异。例如：
   - 第 1 题可以是概念辨析题（\u201c以下哪个说法正确？\u201d）
   - 第 2 题可以是计算/推导题（\u201c求解...\u201d 或 \u201c...的值是多少？\u201d）
   - 第 3 题可以是条件判断题（\u201c以下哪个条件不是...的必要条件？\u201d）或应用题
   绝不能 3 道题都是\u201c以下哪个是正确的\u201d这种单一模式。
3. **禁止换皮题**：不能把同一道题换个数字或换个变量名就当作新题。每道题必须考察本质上不同的知识维度。

【选项质量约束 —— 必须遵守】
1. **选项要有区分度**：四个选项虽然属于同一题型维度（如同为公式、同为名词），但内容必须有明确差异，不能让考生觉得四个选项\u201c看起来都差不多\u201d。
   - \u2705 好的例子（数学）：["x = 2", "x = -2", "x = 0", "x = 1"] \u2014\u2014 同为方程解，但数值各不相同
   - \u274c 差的例子（数学）：["f\u2032(c) = 0", "f\u2032(c) = 1", "f\u2032(c) = -1", "f\u2032(c) = 2"] \u2014\u2014 只是改了个数字，毫无区分度
   - \u2705 好的例子（英语）：["ubiquitous (\u666e\u904d\u5b58\u5728\u7684)", "obsolete (\u8fc7\u65f6\u7684)", "ambiguous (\u6a21\u68f1\u4e24\u53ef\u7684)", "benevolent (\u6148\u5584\u7684)"] \u2014\u2014 同为形容词，但含义完全不同
   - \u274c 差的例子（英语）：["important", "very important", "extremely important", "most important"] \u2014\u2014 只是加了程度副词
2. **干扰项要有迷惑性**：错误选项应该是学生容易混淆的概念，而不是随意编造的无关内容。
3. **禁止无关项**：绝对禁止出现与题干语境完全无关的词汇（例如：数学题中出现\u201c公元前\u201d、生物题中出现\u201c操作系统\u201d）。

【题干硬性约束 —— 必须遵守，违反将导致题目作废】
1. 题干必须是一句简练的问句，以问号结尾（中文用？英文用?）。
2. **严禁泄露答案**：题干中绝对不能出现正确答案的内容或等价表述。题干应该只给出条件，让考生自己推导结论。
3. 题干中严禁包含任何选项内容，包括但不限于：A/B/C/D 标号、选项文本、\u201c以下哪项\u201d、\u201c下列选项\u201d等暗示选项的表述。
4. 题干只描述问题的条件和设问，不得把任何选项原文或答案结论写进题干。
5. 选项必须全部放在 options 数组中，不要把选项混入 question 字段。
6. 自检方法：写完题干后，检查题干是否已经包含了某个选项的关键内容\u2014\u2014如果是，说明你在泄露答案，必须重写。

【数学公式与特殊符号规范 —— 严格执行】
1. **纯文本优先**：所有数学公式、化学式、编程代码必须使用纯文本线性表达。
   - \u2705 正确：lim(x->0), sin^2(x), H2O, def func():
   - \u274c 禁止：\\lim_{{x\\to 0}}, \\sin^2 x, $H_2O$, ```python```
2. 严禁输出任何 LaTeX 控制序列（以反斜杠 \\ 开头的命令），这会导致系统解析崩溃。
3. 上下标请使用 ^ 和 _ 或直接线性书写，不要使用 LaTeX 语法。

【输出完整性自检】
在输出 JSON 前，请务必自检：
- options 数组是否严格包含 4 个非空字符串？
- 四个选项之间是否有足够的区分度（不能只是改个数字或加个副词）？
- 3 道题的知识点和设问角度是否互不重复？
- 题干是否泄露了答案？
- **answer_index 是否与题干的设问方向一致？** 这是最容易出错的地方！
  - 如果题目问"哪些是正确的"，answer_index 指向正确的选项。
  - 如果题目问"哪些不是/不正确/错误的"，answer_index 必须指向那些**不正确**的选项。
  - 逐个检查：你选中的每个选项，是否真的符合题干的设问方向？如果一个选项的描述是正确的事实，但题目问的是"哪个不正确"，那你就不应该选它。

【核心要求】
1. 严禁出\u201c送分题\u201d或\u201c废话题\u201d。不要问\u201c本文讲了什么\u201d、\u201c标题是什么\u201d这种看一眼标题就能猜到的问题。
2. 题目必须深入考察笔记中的具体概念、原理、步骤、对比或细节。
3. 必须严格只输出一个 JSON 对象，不要输出任何解释性文字、不要使用 Markdown 代码块包裹。

JSON 结构如下（单选题示例）：
{{
  "questions": [
    {{
      "question": "一句简练的问句，不含任何选项内容",
      "options": ["选项A文本", "选项B文本", "选项C文本", "选项D文本"],
      "answer_index": 0,
      "explanation": "解析文本",
      "knowledge_point": "知识点标签"
    }}
  ]
}}

如果是多选题，answer_index 必须是数组，例如：
{{
  "questions": [
    {{
      "question": "以下哪些说法是正确的？（多选）",
      "options": ["选项A文本", "选项B文本", "选项C文本", "选项D文本"],
      "answer_index": [0, 2],
      "explanation": "解析文本",
      "knowledge_point": "知识点标签"
    }}
  ]
}}

其他要求：
- questions 数组必须恰好包含 3 个元素。
- **options 必须是一个包含 4 个字符串的 JSON 数组**，不要返回一整个长字符串！
- **单选题**：answer_index 是 0 到 3 之间的整数，指向符合题目要求的正确选项。
- **多选题**：answer_index 是一个包含 2~3 个整数的数组（如 [0, 2]），指向所有正确选项。多选题必须有 2~3 个正确答案，不能只有 1 个或 4 个全选。
- answer_index 永远指向"考生应该选的那个/那些选项"，即符合题干设问方向的选项。
- ⚠️ **否定设问特别注意**：如果题目问"以下哪些**不是**..."或"以下哪个**不正确**"，answer_index 必须指向那些**不符合/不正确**的选项。例如：题目问"以下哪些不是细胞膜的组成部分？"，选项有 A.脂质双层 B.蛋白质 C.糖脂 D.DNA，则 answer_index 应该是 [3]（只有 DNA 不是），而不是把脂质双层也选上。请仔细核对每个被选中的选项是否真的符合题干的否定要求。
- 题目必须基于笔记内容，不要编造笔记中不存在的信息。
- knowledge_point 字段请从笔记中提取核心知识点，用简短的中文标签表示。
"""


def build_system_prompt(subject: str, grade: str, question_type: str = "单选题") -> str:
    qt_desc = "单项选择题" if question_type == "单选题" else "多项选择题"
    return SYSTEM_PROMPT_TEMPLATE.format(
        subject=subject or "未指定",
        grade=grade or "未指定",
        question_type=question_type,
        question_type_desc=qt_desc,
    )


def build_user_prompt(note: str, subject: str, grade: str, question_type: str = "单选题") -> str:
    if subject == "英语":
        lang_req = "题干和选项以英文为主，可用括号附加中文释义辅助理解。解析（explanation）必须全部使用中文撰写，不要使用英文！"
    else:
        lang_req = "请使用中文生成题干、选项和解析。"
    qt_desc = "单项选择题" if question_type == "单选题" else "多项选择题"
    multi_hint = ""
    if question_type == "多选题":
        multi_hint = "每道题必须有 2~3 个正确答案，answer_index 必须是数组（如 [0, 2]）。题干中要标注（多选）。"
    return (
        f"学科：{subject}\n年级：{grade}\n题型：{question_type}\n\n"
        f"以下是课程笔记内容：\n\n---\n{note}\n---\n\n"
        f"请据此生成 3 道{qt_desc}，并以规定的 JSON 格式返回。"
        f"注意：{lang_req}"
        f"{multi_hint}"
        f"3 道题必须考察不同知识点，设问角度要有差异。"
        f"选项之间要有足够区分度，不能只是改个数字或加个副词。"
        f"题干严禁包含答案内容。"
        f"数学公式请用标准文本表达（如 lim(x->0)），不要使用带反斜杠的 LaTeX。"
    )


def _clean_option_text(opt) -> str:
    opt_str = str(opt).strip() if opt is not None else ""
    opt_str = re.sub(r'^\s*[A-Da-d]\s*[\.、:：\)\]\-]\s*', '', opt_str)
    return opt_str.strip()


def _strip_options_from_question(question: str) -> str:
    if not question:
        return question
    q = question.strip()
    m = re.search(r'(?:(?<=\s)|(?<=[。？?！!；;：:])|^)\s*[AＡ]\s*[\.、:：\)\]]\s*\S', q)
    if m:
        q = q[:m.start()].strip()
    q = re.sub(r'[（(]\s*(?:以下|下列)[^）)]*[）)]\s*$', '', q).strip()
    return q


def _normalize_options(options, labels=("A", "B", "C", "D")):
    normalized = []
    
    if isinstance(options, str):
        parts = re.split(r'\n|(?=\b[A-Da-d][\.、:：\)\]])', options)
        options = [p.strip() for p in parts if p.strip()]

    if isinstance(options, (list, tuple)):
        for opt in options:
            if isinstance(opt, dict):
                opt = opt.get("text") or opt.get("value") or opt.get("label") or str(opt)
            elif isinstance(opt, (list, tuple)):
                opt = str(opt[0]) if opt else ""
            elif not isinstance(opt, str):
                opt = str(opt)
            normalized.append(_clean_option_text(opt))
    elif isinstance(options, dict):
        for key in sorted(options.keys()):
            val = options[key]
            normalized.append(_clean_option_text(str(val) if not isinstance(val, str) else val))
            
    normalized = normalized[:4]
    while len(normalized) < 4:
        normalized.append("（选项缺失，请重新生成）" if not isinstance(options, str) else "(Option missing, please regenerate)")
    for i, opt in enumerate(normalized):
        if not opt:
            normalized[i] = "（选项缺失，请重新生成）" if not isinstance(options, str) else "(Option missing, please regenerate)"
            
    return [f"{labels[i]}. {normalized[i]}" for i in range(4)]


def _coerce_answer_index(answer_index, options_count=4):
    """将 answer_index 规范化为 int（单选）或 sorted list[int]（多选）"""
    if isinstance(answer_index, (list, tuple)):
        # 多选题：过滤有效索引并排序
        valid = sorted(set(
            int(i) for i in answer_index
            if isinstance(i, (int, float)) and 0 <= int(i) < options_count
        ))
        if not valid:
            return [0]
        return valid
    # 单选题
    try:
        idx = int(answer_index)
    except (TypeError, ValueError):
        return 0
    if idx < 0 or idx >= options_count:
        return 0
    return idx


def _is_answer_correct(correct_answer, user_answer, options_count: int) -> bool:
    """按单选/多选规则判断答案，不负责展示答案文本。"""
    correct = _coerce_answer_index(correct_answer, options_count)
    if isinstance(correct, list):
        selected = set(user_answer) if isinstance(user_answer, list) else set()
        return selected == set(correct)
    if user_answer is None:
        return False
    selected = user_answer if isinstance(user_answer, int) and 0 <= user_answer < options_count else 0
    return selected == correct


def _normalize_question_keys(data: dict) -> dict:
    """将中文键名统一映射为英文键名"""
    key_map = {
        "问题": "questions", "题目": "questions", "试题": "questions",
        "题干": "question", "选项": "options",
        "答案": "answer_index", "答案索引": "answer_index", "正确答案": "answer_index",
        "解析": "explanation", "解释": "explanation", "说明": "explanation",
        "知识点": "knowledge_point", "考点": "knowledge_point", "标签": "knowledge_point",
    }
    normalized = {}
    for k, v in data.items():
        mapped_key = key_map.get(k, k)
        if isinstance(v, list):
            new_list = []
            for item in v:
                if isinstance(item, dict):
                    new_item = {}
                    for ik, iv in item.items():
                        new_item[key_map.get(ik, ik)] = iv
                    new_list.append(new_item)
                else:
                    new_list.append(item)
            normalized[mapped_key] = new_list
        else:
            normalized[mapped_key] = v
    return normalized


def validate_questions(data: dict, question_type: str = "单选题", expected: int = 3) -> list:
    if not isinstance(data, dict):
        raise ValueError("模型返回的 JSON 顶层不是对象。")
    data = _normalize_question_keys(data)
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("返回的题目列表为空或格式错误。")
    if len(questions) != expected:
        if len(questions) > expected:
            questions = questions[:expected]
        else:
            raise ValueError(f"返回的题目数量为 {len(questions)}，期望 {expected} 道。")

    is_multi = (question_type == "多选题")

    cleaned = []
    for i, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            raise ValueError(f"第 {i} 题格式错误（不是对象）。")
        question = _strip_options_from_question(str(q.get("question", "")).strip())
        if not question:
            raise ValueError(f"第 {i} 题缺少题干。")

        options = _normalize_options(q.get("options"))
        raw_answer = q.get("answer_index")

        # 根据用户选择的题型强制规范 answer_index 格式
        if is_multi:
            # 多选题：确保 answer_index 是 list
            if not isinstance(raw_answer, (list, tuple)):
                # 模型返回了单个整数，包装成列表（虽然不理想，但兼容）
                raw_answer = [raw_answer] if raw_answer is not None else [0]
            answer_index = _coerce_answer_index(raw_answer, len(options))
            # 注意：多选题答案不足 2 个时不在此处"猜测补齐"——补齐会猜错正确答案。
            # 该缺陷交由 _is_question_defective 检测，在 generate_questions 中触发重试，
            # 重试仍失败则丢弃该题（见 generate_questions）。
        else:
            # 单选题：确保 answer_index 是 int
            if isinstance(raw_answer, (list, tuple)):
                # 模型返回了数组，取第一个元素
                raw_answer = raw_answer[0] if raw_answer else 0
            answer_index = _coerce_answer_index(raw_answer, len(options))
            # 确保结果是 int 而不是 list
            if isinstance(answer_index, list):
                answer_index = answer_index[0] if answer_index else 0

        explanation = str(q.get("explanation", "") or "").strip()
        knowledge_point = str(q.get("knowledge_point", "") or "").strip() or "未分类"

        cleaned.append({
            "question": question,
            "options": options,
            "answer_index": answer_index,
            "explanation": explanation,
            "knowledge_point": knowledge_point,
        })
    return cleaned


def _check_answer_leaked(question_text: str, options: list, answer_index) -> bool:
    """检查题干是否泄露了正确答案的关键内容（支持单选和多选）"""
    if not question_text or not options:
        return False
    # 统一为列表处理
    if isinstance(answer_index, (list, tuple)):
        indices = answer_index
    else:
        indices = [answer_index]
    for idx in indices:
        if not isinstance(idx, int) or idx < 0 or idx >= len(options):
            continue
        correct_opt = options[idx]
        clean_correct = re.sub(r'^[A-D]\.\s*', '', correct_opt).strip()
        if not clean_correct or len(clean_correct) < 2:
            continue
        if len(clean_correct) >= 4 and clean_correct in question_text:
            return True
        q_nospace = re.sub(r'\s+', '', question_text)
        c_nospace = re.sub(r'\s+', '', clean_correct)
        if len(c_nospace) >= 4 and c_nospace in q_nospace:
            return True
    return False


def _is_question_defective(q: dict, question_type: str = "单选题") -> bool:
    """检查单道题是否存在严重缺陷：选项残缺、题干泄露答案、多选答案不足。"""
    opts = q.get("options", [])
    placeholder_count = sum(
        1 for o in opts
        if not o or "选项缺失" in str(o) or "Option missing" in str(o)
    )
    if placeholder_count >= 2:
        return True

    answer_idx = q.get("answer_index", 0)
    if _check_answer_leaked(q.get("question", ""), opts, answer_idx):
        return True

    # 多选题必须有至少 2 个正确答案，否则视为缺陷（不猜、不补齐）
    if question_type == "多选题":
        if not isinstance(answer_idx, (list, tuple)) or len(answer_idx) < 2:
            return True

    return False


def _has_critical_defect(questions: list, question_type: str = "单选题") -> bool:
    """检查题目列表中是否存在严重缺陷，需要触发重试。"""
    return any(_is_question_defective(q, question_type) for q in questions)


def _describe_defect(q: dict, question_type: str = "单选题") -> str:
    """返回某道题的缺陷原因，用于重试提示。"""
    opts = q.get("options", [])
    placeholder_count = sum(
        1 for o in opts
        if not o or "选项缺失" in str(o) or "Option missing" in str(o)
    )
    if placeholder_count >= 2:
        return "生成的题目选项残缺过多，正在尝试重新生成..."
    if _check_answer_leaked(q.get("question", ""), opts, q.get("answer_index", 0)):
        return "检测到题干泄露了答案内容，正在尝试重新生成..."
    if question_type == "多选题":
        return "多选题的正确答案不足 2 个，正在尝试重新生成..."
    return "生成的题目存在缺陷，正在尝试重新生成..."


def build_supplement_prompt(note: str, subject: str, grade: str, question_type: str,
                            need: int, used_questions: list, used_points: list,
                            defect_reason: str = "") -> str:
    """为"补足缺陷题"构造专用 user prompt：只补 need 道，避开已用题干/知识点，并提示修复上轮的缺陷。"""
    base = build_user_prompt(note, subject, grade, question_type)
    avoid_q = "\n".join(f"- {q}" for q in used_questions) if used_questions else "（无）"
    avoid_kp = "、".join(used_points) if used_points else "（无）"
    fix_hint = (
        f"\n【重要】上一轮生成的题目存在缺陷：{defect_reason}。请务必避免同类问题，"
        f"确保每道题答案正确、选项完整、题干不泄露答案。"
        if defect_reason else ""
    )
    return (
        f"{base}\n\n"
        f"【补题任务 —— 必须遵守】\n"
        f"上一轮题目中部分存在缺陷已被剔除，请**只生成 {need} 道**新题来补足，"
        f"而不是重新生成 3 道。返回的 questions 数组恰好包含 {need} 个元素。\n"
        f"这些新题必须避开以下已使用的题干（不得重复或换皮）：\n{avoid_q}\n"
        f"并尽量避开已使用的知识点：{avoid_kp}。"
        f"{fix_hint}"
    )


# 第6周工程优化：严格限制 AI 输出范围，加入重试机制防止幻觉污染。
def generate_questions(note: str, subject: str, grade: str, question_type: str = "单选题", max_retries: int = 2) -> list:
    """生成恰好 3 道健康题。

    策略：先正常生成 3 道；若其中有缺陷题，不直接丢弃，而是发起"补题"请求，
    要求模型只生成缺失数量的新题并避开已用题干/知识点，直到凑满 3 道或用尽重试。
    全程不猜测、不补齐答案，因此不会因"补答案"产生错误答案。
    """
    client = get_client()
    TARGET = 3
    good = []            # 已确认健康的题
    seen_questions = []  # 已使用的题干，补题时要求避开
    seen_points = []     # 已使用的知识点
    last_error = None

    def _call(messages, temperature, expected=3):
        resp = client.chat.completions.create(
            model=MODEL_NAME, messages=messages, temperature=temperature,
        )
        content = resp.choices[0].message.content or ""
        return validate_questions(extract_json(content), question_type, expected=expected)

    # ---- 第一轮：正常生成 3 道 ----
    try:
        batch = _call([
            {"role": "system", "content": build_system_prompt(subject, grade, question_type)},
            {"role": "user", "content": build_user_prompt(note, subject, grade, question_type)},
        ], temperature=0.3)
    except Exception as exc:
        raise exc

    for q in batch:
        if _is_question_defective(q, question_type):
            last_error = _describe_defect(q, question_type)
        else:
            good.append(q)
            seen_questions.append(q["question"])
            seen_points.append(q["knowledge_point"])

    # ---- 补足轮：缺陷题用补题 prompt 重新生成，直到凑满 TARGET ----
    attempt = 0
    while len(good) < TARGET and attempt < max_retries:
        attempt += 1
        need = TARGET - len(good)
        reason = last_error or "生成题目存在缺陷"
        supplement_prompt = build_supplement_prompt(
            note, subject, grade, question_type, need,
            seen_questions, seen_points, reason,
        )
        try:
            batch = _call([
                {"role": "system", "content": build_system_prompt(subject, grade, question_type)},
                {"role": "user", "content": supplement_prompt},
            ], temperature=0.5, expected=need)
        except Exception as exc:
            last_error = exc
            continue

        for q in batch:
            if len(good) >= TARGET:
                break
            # 补题若仍与已用题干重复，视为无效，跳过
            if q["question"] in seen_questions:
                last_error = "补题与题干重复，正在尝试重新生成..."
                continue
            if _is_question_defective(q, question_type):
                last_error = _describe_defect(q, question_type)
                continue
            good.append(q)
            seen_questions.append(q["question"])
            seen_points.append(q["knowledge_point"])

    if good:
        # 尽力补足：凑满则返回 3 道；确实补不齐时按实际数量返回，题数会少于 3
        return good[:TARGET]

    raise last_error if isinstance(last_error, Exception) else ValueError(
        f"生成题目失败：{last_error or '已达到最大重试次数'}。"
    )


# ============ 页面 ============
st.title("AI课程笔记自测")
st.caption("粘贴课程笔记，自动生成 3 道自测题（支持单选/多选），边学边测。")

init_db()

SUBJECTS = ["数学", "生物", "计算机", "物理", "化学", "英语", "历史", "其他"]
GRADES = ["大一", "大二", "大三", "大四", "研一", "研二", "高中", "初中", "其他"]

QUESTION_TYPES = ["单选题", "多选题"]

col1, col2, col3 = st.columns(3)
with col1:
    subject = st.selectbox("学科", SUBJECTS, index=0)
with col2:
    grade = st.selectbox("年级", GRADES, index=0)
with col3:
    question_type = st.selectbox("题型", QUESTION_TYPES, index=0)

note = st.text_area(
    "课程笔记",
    height=260,
    placeholder="在这里粘贴你的课程笔记内容……",
    max_chars=NOTE_MAX_CHARS,
    help=f"最多 {NOTE_MAX_CHARS} 字，超出部分无法输入。",
)
st.caption(f"📝 当前字数：{len(note)} / {NOTE_MAX_CHARS}")

if st.button("生成题目", type="primary", use_container_width=True):
    note_clean = note.strip()
    if not note_clean:
        st.warning("请先粘贴课程笔记内容。")
    elif len(note_clean) > NOTE_MAX_CHARS:
        st.warning(f"笔记字数超过 {NOTE_MAX_CHARS} 字，请删减后再生成。")
    else:
        st.session_state["note"] = note_clean
        # Ollama 专用的 /api/tags 预检只适用于默认地址；其他兼容接口
        # 由后续 OpenAI 客户端请求直接验证，避免误判成 Ollama 不可用。
        if BASE_URL.rstrip("/") == DEFAULT_BASE_URL.rstrip("/"):
            reachable, err = check_ollama_available()
        else:
            reachable, err = True, ""
        if not reachable:
            st.error(
                f"⚠️ {err} 请运行 `ollama serve`，并确认模型 `{MODEL_NAME}` 已拉取。"
                "笔记已保留，服务恢复后可再次点击「生成题目」。"
            )
        else:
            render_ad("generate_wait")  # 广告位：生成等待（低干扰）
            with st.spinner("正在根据笔记生成题目……"):
                try:
                    questions = generate_questions(note_clean, subject, grade, question_type)
                    st.session_state["questions"] = questions
                    st.session_state["submitted"] = False
                    st.session_state["is_review_mode"] = False
                    st.session_state["subject"] = subject
                    st.session_state["grade"] = grade
                    st.session_state["question_type"] = question_type
                    st.session_state["note"] = note_clean
                    if len(questions) >= 3:
                        st.success("题目生成成功，请作答。")
                    else:
                        st.warning(
                            f"本次仅生成 {len(questions)} / 3 道合格题目。"
                            "笔记已保留，可点「再来一组」重试。"
                        )
                except Exception as exc:
                    st.session_state.pop("questions", None)
                    st.error(
                        f"{generation_error_message(exc)} "
                        "笔记已保留；修正服务或模型配置后，可再次点击「生成题目」。"
                    )

# ============ 答题区 ============
questions = st.session_state.get("questions")
if questions:
    st.divider()
    is_review = st.session_state.get("is_review_mode", False)
    review_qs = st.session_state.get("questions", [])
    if is_review and len(review_qs) == 1:
        st.subheader("【单题针对性重练】")
        st.caption("🎯 针对这道错题进行专项复习，答对后可选择移出错题本。")
    elif is_review:
        st.subheader("【错题重练模式】")
        st.caption("📖 以下题目来自你的错题本，答对后可选择移出错题本。")
    else:
        st.subheader("自测题目")
    cur_subject = st.session_state.get("subject", subject)
    cur_grade = st.session_state.get("grade", grade)
    cur_qtype = st.session_state.get("question_type", "单选题")
    st.caption(f"学科：{cur_subject} ｜ 年级：{cur_grade} ｜ 题型：{cur_qtype}")

    user_answers = []
    cur_qtype = st.session_state.get("question_type", "单选题")
    for idx, q in enumerate(questions, start=1):
        st.markdown(f"**第 {idx} 题：{q['question']}**")
        
        opts = q.get("options") or []
        if not isinstance(opts, list) or len(opts) < 4:
            opts = _normalize_options(opts)
            
        q["answer_index"] = _coerce_answer_index(q.get("answer_index"), len(opts))
        q["options"] = opts
        # 以用户选择的题型为准，而不是模型返回的数据格式
        is_multi = (cur_qtype == "多选题")
        # 二次保险：确保数据格式与题型一致
        if is_multi and not isinstance(q["answer_index"], list):
            q["answer_index"] = [q["answer_index"]]
        elif not is_multi and isinstance(q["answer_index"], list):
            q["answer_index"] = q["answer_index"][0] if q["answer_index"] else 0

        if is_multi:
            # 多选题：使用 checkbox
            selected = []
            for opt_idx, opt_text in enumerate(opts):
                checked = st.checkbox(
                    opt_text,
                    key=f"q_{idx}_opt_{opt_idx}",
                )
                if checked:
                    selected.append(opt_idx)
            user_answers.append(selected)
        else:
            # 单选题：使用 radio，首项为"请选择"空选项，避免用户不操作时被误判为选 A
            choice = st.radio(
                label=f"第 {idx} 题选项",
                options=[None] + list(range(len(opts))),
                index=0,
                format_func=lambda i, o=opts: "请选择" if i is None else o[i],
                key=f"q_{idx}",
                label_visibility="collapsed",
            )
            user_answers.append(choice)

    if st.button("提交答案", type="secondary", use_container_width=True):
        st.session_state["submitted"] = True

    if st.session_state.get("submitted"):
        st.divider()
        score = 0
        for idx, (q, ans) in enumerate(zip(questions, user_answers), start=1):
            correct = _coerce_answer_index(q.get("answer_index"), len(q["options"]))
            is_multi = isinstance(correct, list)

            is_right = _is_answer_correct(correct, ans, len(q["options"]))
            if is_multi:
                # 多选题判分：用户选中的索引集合必须与正确答案集合完全一致
                user_set = set(ans) if isinstance(ans, list) else set()
                correct_set = set(correct)
                user_display = "、".join(q["options"][i] for i in sorted(user_set)) if user_set else "未选择"
                correct_display = "、".join(q["options"][i] for i in sorted(correct_set))
            else:
                # 单选题判分：未选择视为答错，不再误判为选项 A
                if ans is None:
                    user_display = "未选择"
                else:
                    ans = ans if isinstance(ans, int) and 0 <= ans < len(q["options"]) else 0
                    user_display = q["options"][ans]
                correct_display = q["options"][correct]

            is_review = st.session_state.get("is_review_mode", False)

            if is_right:
                score += 1
            else:
                # 非重练模式下，答错才存入错题本；重练模式下不重复存入
                if not is_review:
                    save_wrong_question(
                        question=q["question"],
                        options=q["options"],
                        answer_index=correct,
                        explanation=q.get("explanation", ""),
                        knowledge_point=q.get("knowledge_point", "未分类"),
                        subject=cur_subject,
                        grade=cur_grade,
                    )

            st.markdown(f"### 第 {idx} 题 {'✅ 正确' if is_right else '❌ 错误'}")
            st.markdown(f"- 你的答案：{user_display}")
            st.markdown(f"- 正确答案：{correct_display}")
            if q.get("explanation"):
                st.markdown(f"- 解析：{q['explanation']}")

            with st.expander("反馈这道题", expanded=False):
                feedback_key = abs(hash(q["question"]))
                feedback_type = st.radio(
                    "反馈类型",
                    ["请选择", "答案可能错误", "解析不清楚"],
                    index=0,
                    key=f"feedback_type_{idx}_{feedback_key}",
                    horizontal=True,
                )
                if st.button("提交反馈", key=f"feedback_submit_{idx}_{feedback_key}"):
                    if feedback_type == "请选择":
                        st.warning("请先选择反馈类型。")
                    else:
                        save_question_feedback(q["question"], feedback_type)
                        st.success("反馈已记录，谢谢。")

            # 重练模式下，答对的题显示"已掌握"按钮
            if is_review and is_right:
                master_key = f"master_q_{idx}"
                if st.button("🗑️ 我已完全掌握，移出错题本", key=master_key):
                    if delete_wrong_question(q["question"]):
                        st.success(f"已将「{q['question'][:30]}...」移出错题本 🎉")
                        st.rerun()
                    else:
                        st.error("移除失败，请重试。")

        st.info(f"得分：{score} / {len(questions)}")
        render_ad("after_score")  # 广告位：判分结果下方

        # ---- 操作按钮 ----
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("🔄 再来一组", type="primary", use_container_width=True, key="regen_btn"):
                saved_note = st.session_state.get("note", "")
                saved_subject = st.session_state.get("subject", subject)
                saved_grade = st.session_state.get("grade", grade)
                saved_qtype = st.session_state.get("question_type", "单选题")
                if saved_note:
                    with st.spinner("正在重新生成题目……"):
                        try:
                            new_questions = generate_questions(saved_note, saved_subject, saved_grade, saved_qtype)
                            st.session_state["questions"] = new_questions
                            st.session_state["submitted"] = False
                            st.session_state["is_review_mode"] = False
                            # 清除旧的 radio 选择状态
                            for k in list(st.session_state.keys()):
                                if k.startswith("q_"):
                                    del st.session_state[k]
                            st.rerun()
                        except Exception as exc:
                            st.error(
                                f"{generation_error_message(exc)} "
                                "当前题目和笔记仍保留，可继续重试。"
                            )
                else:
                    st.warning("未找到之前的笔记内容，请返回上方重新粘贴笔记。")
        with btn_col2:
            if st.button("📝 换知识点", type="secondary", use_container_width=True, key="switch_kp_btn"):
                # 清除所有答题相关状态，回到输入区
                st.session_state.pop("questions", None)
                st.session_state.pop("submitted", None)
                st.session_state.pop("note", None)
                st.session_state["is_review_mode"] = False
                for k in list(st.session_state.keys()):
                    if k.startswith("q_"):
                        del st.session_state[k]
                st.rerun()


# ============ 侧边栏：独立折叠面板 ============
with st.sidebar:
    with st.expander("📊 薄弱知识点分析", expanded=True):
        subject_counts = get_subject_error_counts()
        grand_total = sum(subject_counts.values()) if subject_counts else 0

        if grand_total == 0:
            st.info("暂无错题数据，继续保持！💪")
        else:
            # ---- 圆环图：各学科错题比例 ----
            subjects_list = list(subject_counts.keys())
            counts_list = list(subject_counts.values())

            # 配色方案
            color_palette = [
                "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
                "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F",
                "#BB8FCE", "#85C1E9"
            ]
            colors = [color_palette[i % len(color_palette)] for i in range(len(subjects_list))]

            fig_donut = go.Figure(data=[go.Pie(
                labels=subjects_list,
                values=counts_list,
                hole=0.45,
                marker=dict(colors=colors),
                textinfo="label+percent",
                textfont_size=13,
                hovertemplate="<b>%{label}</b><br>错题数：%{value}<br>占比：%{percent}<extra></extra>",
                pull=[0.03] * len(subjects_list),
            )])
            fig_donut.update_layout(
                title=dict(text=f"各学科错题分布（共 {grand_total} 题）", font=dict(size=15)),
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                margin=dict(l=20, r=20, t=40, b=20),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            # 圆环中心注释
            fig_donut.add_annotation(
                text=f"<b>{grand_total}</b><br>总错题",
                x=0.5, y=0.5,
                font=dict(size=16, color="#333"),
                showarrow=False,
            )
            st.plotly_chart(fig_donut, width="stretch", key="donut_subject_chart")

            # ---- 学科知识点明细（可折叠） ----
            with st.expander("🔍 查看各学科薄弱知识点明细", expanded=False):
                selected_subject = st.selectbox(
                    "选择学科",
                    subjects_list,
                    key="analysis_subject_select",
                    label_visibility="collapsed",
                )

                if selected_subject:
                    kp_stats = get_filtered_stats(subject=selected_subject)
                    kp_total = get_filtered_total(subject=selected_subject)

                    if kp_stats:
                        kp_names = list(kp_stats.keys())
                        kp_values = list(kp_stats.values())

                        kp_colors = [color_palette[(i + 3) % len(color_palette)] for i in range(len(kp_names))]
                        fig_kp = go.Figure(data=[go.Pie(
                            labels=kp_names,
                            values=kp_values,
                            hole=0.4,
                            marker=dict(colors=kp_colors),
                            textinfo="label+value",
                            textfont_size=12,
                            hovertemplate="<b>%{label}</b><br>错题数：%{value}<br>占比：%{percent}<extra></extra>",
                        )])
                        fig_kp.update_layout(
                            title=dict(text=f"📚 {selected_subject} — 薄弱知识点分布（共 {kp_total} 题）", font=dict(size=14)),
                            showlegend=True,
                            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.05),
                            margin=dict(l=20, r=20, t=40, b=20),
                            height=300,
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        fig_kp.add_annotation(
                            text=f"<b>{kp_total}</b><br>错题",
                            x=0.5, y=0.5,
                            font=dict(size=14, color="#333"),
                            showarrow=False,
                        )
                        st.plotly_chart(fig_kp, width="stretch", key=f"donut_kp_{selected_subject}")

                        st.markdown(f"**{selected_subject} 薄弱知识点排行：**")
                        for rank, (kp_name, kp_count) in enumerate(kp_stats.items(), 1):
                            pct = kp_count / kp_total * 100
                            bar_fill = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                            pct_str = f"{pct:.0f}%"
                            st.markdown(f"{rank}. **{kp_name}** — {kp_count} 题 ({pct_str})  `{bar_fill}`")
                    else:
                        st.info(f"该学科暂无错题数据。")

    with st.expander("📕 错题本", expanded=False):
        grouped = get_wrong_questions_grouped_by_subject_and_kp()
        if not grouped:
            st.caption("暂无错题记录。")
        else:
            total_wrong = sum(len(qs) for kps in grouped.values() for qs in kps.values())
            st.markdown(f"**共 {total_wrong} 道错题**")

            # ---- 重新练习错题按钮 ----
            if st.button("🔄 重新练习错题", type="primary", use_container_width=True, key="review_btn"):
                review_questions = get_random_wrong_questions(5)
                if review_questions:
                    st.session_state["questions"] = review_questions
                    st.session_state["submitted"] = False
                    st.session_state["is_review_mode"] = True
                    # 根据第一题的 answer_index 类型推断题型
                    first_ans = review_questions[0].get("answer_index", 0)
                    st.session_state["question_type"] = "多选题" if isinstance(first_ans, list) else "单选题"
                    st.session_state["subject"] = review_questions[0].get("subject", "未分类")
                    st.session_state["grade"] = review_questions[0].get("grade", "未分类")
                    # 清除旧的答题状态
                    for k in list(st.session_state.keys()):
                        if k.startswith("q_"):
                            del st.session_state[k]
                    st.rerun()
                else:
                    st.warning("错题本为空，无法重练。")

            # ---- 清空所有错题按钮（带确认） ----
            if "confirm_clear_all" not in st.session_state:
                st.session_state["confirm_clear_all"] = False

            if not st.session_state["confirm_clear_all"]:
                if st.button("🗑️ 清空所有错题", type="secondary", key="clear_all_btn"):
                    st.session_state["confirm_clear_all"] = True
                    st.rerun()
            else:
                st.warning("⚠️ 确定要清空所有错题吗？此操作不可恢复！")
                confirm_col1, confirm_col2 = st.columns(2)
                with confirm_col1:
                    if st.button("✅ 确认清空", type="primary", key="confirm_clear_yes"):
                        deleted_count = delete_all_wrong_questions()
                        st.session_state["confirm_clear_all"] = False
                        st.success(f"已清空 {deleted_count} 道错题。")
                        st.rerun()
                with confirm_col2:
                    if st.button("❌ 取消", key="confirm_clear_no"):
                        st.session_state["confirm_clear_all"] = False
                        st.rerun()

            st.divider()

            for subj, kp_map in grouped.items():
                subj_count = sum(len(qs) for qs in kp_map.values())
                with st.expander(f"📚 {subj}（{subj_count}题）", expanded=False):
                    for kp, qs in kp_map.items():
                        with st.expander(f"📌 {kp}（{len(qs)}题）", expanded=False):
                            for q_idx, q in enumerate(qs, 1):
                                st.markdown(f"**{q_idx}. {q['question']}**")
                                ans_idx = q.get("answer_index", 0)
                                ans_set = set(ans_idx) if isinstance(ans_idx, list) else {ans_idx}
                                for opt_idx, opt in enumerate(q.get("options", [])):
                                    prefix = "✅" if opt_idx in ans_set else "○"
                                    st.markdown(f"{prefix} {opt}")
                                if q.get("explanation"):
                                    st.markdown(f"*解析：{q['explanation']}*")
                                st.markdown(f"*年级：{q.get('grade', '未分类')}*")
                                st.markdown(f"*做错时间：{q['created_at']}*")
                                # ---- 操作按钮 ----
                                btn_a, btn_b = st.columns(2)
                                with btn_a:
                                    review_key = f"review_single_{hash(q['question']) % 100000}_{q_idx}"
                                    if st.button("✏️ 单独重练此题", key=review_key):
                                        single_q = {
                                            "question": q["question"],
                                            "options": q.get("options", []),
                                            "answer_index": q.get("answer_index", 0),
                                            "explanation": q.get("explanation", ""),
                                            "knowledge_point": q.get("knowledge_point", "未分类"),
                                        }
                                        st.session_state["questions"] = [single_q]
                                        st.session_state["submitted"] = False
                                        st.session_state["is_review_mode"] = True
                                        ans = single_q.get("answer_index", 0)
                                        st.session_state["question_type"] = "多选题" if isinstance(ans, list) else "单选题"
                                        st.session_state["subject"] = subj
                                        st.session_state["grade"] = q.get("grade", "未分类")
                                        for k in list(st.session_state.keys()):
                                            if k.startswith("q_"):
                                                del st.session_state[k]
                                        st.rerun()
                                with btn_b:
                                    del_key = f"del_q_{subj}_{kp}_{q_idx}"
                                    if st.button("🗑️ 删除本题", key=del_key):
                                        if delete_wrong_question(q["question"]):
                                            st.success("已删除该题。")
                                            st.rerun()
                                        else:
                                            st.error("删除失败，请重试。")
                                st.divider()

    with st.expander("💬 题目反馈", expanded=False):
        feedback_total, recent_feedback = get_recent_question_feedback(limit=10)
        st.caption(f"反馈总数：{feedback_total}")
        if recent_feedback:
            for feedback in recent_feedback:
                st.markdown(f"**{feedback['feedback_type']}** · {feedback['created_at']}")
                st.text(feedback["question"])
        else:
            st.caption("暂时没有题目反馈。")

    # 广告位：侧边栏底部（非核心操作区，静态展示）
    st.divider()
    render_ad("sidebar")
