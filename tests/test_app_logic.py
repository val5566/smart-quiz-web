"""Focused unit tests for app.py logic, loaded without running Streamlit UI."""
import ast
import json
import os
import re
import sqlite3
import tempfile
import unittest
import urllib.error
from unittest.mock import patch
from pathlib import Path

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
FUNCTIONS = {
    "_clean_option_text", "_normalize_options", "_coerce_answer_index",
    "_is_answer_correct", "_sanitize_json_text", "_fix_single_quotes",
    "_ensure_json_safe", "_repair_truncated_json", "extract_json",
    "check_ollama_available", "generation_error_message",
    "init_db", "save_question_feedback", "get_recent_question_feedback",
    "is_question_exists", "save_wrong_question",
    "delete_wrong_question", "get_random_wrong_questions",
}


CONFIG_NAMES = {"DEFAULT_BASE_URL", "API_KEY", "BASE_URL", "MODEL_NAME"}


def load_model_config():
    """Evaluate only app.py's model configuration assignments, without loading .env or UI."""
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
    assignments = []
    found = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        selected = names & CONFIG_NAMES
        if selected:
            assignments.append(node)
            found.update(selected)
    if found != CONFIG_NAMES:
        raise RuntimeError(f"Missing app.py configuration assignments: {sorted(CONFIG_NAMES - found)}")
    namespace = {"os": os}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(APP_PATH), "exec"), namespace)
    return namespace


def load_app_logic():
    """Load selected definitions only; importing app.py would run Streamlit and init_db."""
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
    found = {node.name for node in definitions}
    if found != FUNCTIONS:
        raise RuntimeError(f"Missing app.py functions: {sorted(FUNCTIONS - found)}")
    namespace = {"json": json, "re": re, "sqlite3": sqlite3}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(APP_PATH), "exec"), namespace)
    return namespace


class AppLogicTests(unittest.TestCase):
    def setUp(self):
        self.logic = load_app_logic()
        self.tempdir = tempfile.TemporaryDirectory()
        self.logic["DB_PATH"] = str(Path(self.tempdir.name) / "wrong_questions_test.sqlite")
        self.logic["BASE_URL"] = "http://localhost:11434/v1"
        self.logic["DEFAULT_BASE_URL"] = "http://localhost:11434/v1"
        self.logic["init_db"]()

    def tearDown(self):
        self.tempdir.cleanup()

    def test_model_config_defaults_to_local_ollama(self):
        with patch.dict(os.environ, {}, clear=True):
            config = load_model_config()
        self.assertEqual(config["DEFAULT_BASE_URL"], "http://localhost:11434/v1")
        self.assertEqual(config["BASE_URL"], "http://localhost:11434/v1")
        self.assertEqual(config["MODEL_NAME"], "qwen2.5:7b")
        self.assertEqual(config["API_KEY"], "ollama")

    def test_model_config_reads_custom_environment_values(self):
        custom = {
            "QUIZ_MODEL_BASE_URL": "https://models.example.test/v1",
            "QUIZ_MODEL_NAME": "sample-model",
            "QUIZ_MODEL_API_KEY": "test-key-only",
        }
        with patch.dict(os.environ, custom, clear=True):
            config = load_model_config()
        self.assertEqual(config["BASE_URL"], custom["QUIZ_MODEL_BASE_URL"])
        self.assertEqual(config["MODEL_NAME"], custom["QUIZ_MODEL_NAME"])
        self.assertEqual(config["API_KEY"], custom["QUIZ_MODEL_API_KEY"])
        self.assertNotIn("test-key-only", os.environ.values())

    def test_single_choice_scoring(self):
        check = self.logic["_is_answer_correct"]
        self.assertTrue(check(2, 2, 4))
        self.assertFalse(check(2, 1, 4))

    def test_multi_choice_requires_exact_selection(self):
        check = self.logic["_is_answer_correct"]
        self.assertTrue(check([0, 2], [2, 0], 4))
        self.assertFalse(check([0, 2], [0], 4))
        self.assertFalse(check([0, 2], [0, 1, 2], 4))

    def test_unselected_answers_are_wrong(self):
        check = self.logic["_is_answer_correct"]
        self.assertFalse(check(0, None, 4))
        self.assertFalse(check([0, 2], [], 4))

    def test_extract_json_strips_fence_and_trailing_comma(self):
        parsed = self.logic["extract_json"]('prefix ```json\n{"questions": [],}\n``` suffix')
        self.assertEqual(parsed, {"questions": []})

    def test_extract_json_rejects_invalid_text(self):
        with self.assertRaises(ValueError):
            self.logic["extract_json"]("not json at all")

    def test_error_messages_hide_raw_response_and_distinguish_failures(self):
        describe = self.logic["generation_error_message"]
        self.assertIn("Ollama", describe(type("APIConnectionError", (Exception,), {})()))
        self.assertIn("模型或接口不可用", describe(type("NotFoundError", (Exception,), {"status_code": 404})()))
        malformed = describe(ValueError("模型返回内容不是合法 JSON，敏感响应内容"))
        self.assertIn("输出格式", malformed)
        self.assertNotIn("敏感响应内容", malformed)
        shortage = describe(ValueError("返回的题目数量为 2，期望 3 道。"))
        self.assertIn("题数不足", shortage)

    def test_ollama_probe_reports_ready_unavailable_and_bad_response(self):
        class Response:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *_args):
                return False

        probe = self.logic["check_ollama_available"]
        with patch("urllib.request.urlopen", return_value=Response()):
            self.assertEqual(probe(), (True, ""))
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            ready, message = probe()
            self.assertFalse(ready)
            self.assertIn("未启动或无法连接", message)
        error = urllib.error.HTTPError("url", 500, "server error", {}, None)
        with patch("urllib.request.urlopen", side_effect=error):
            ready, message = probe()
            self.assertFalse(ready)
            self.assertIn("HTTP 500", message)
            self.assertNotIn("server error", message)
        error.close()

    def test_feedback_persists_after_restart_and_is_independent_of_wrong_delete(self):
        question = "Feedback persistence question"
        self.logic["save_wrong_question"](question, ["A", "B", "C", "D"], 0, "Explanation")
        self.logic["save_question_feedback"](question, "解析不清楚")

        # Re-running initialization simulates an application restart and checks migration idempotency.
        self.logic["init_db"]()
        conn = sqlite3.connect(self.logic["DB_PATH"])
        feedback = conn.execute(
            "SELECT question, feedback_type, created_at FROM question_feedback"
        ).fetchone()
        conn.close()
        self.assertEqual(feedback[0], question)
        self.assertEqual(feedback[1], "解析不清楚")
        self.assertTrue(feedback[2])
        total, recent = self.logic["get_recent_question_feedback"](10)
        self.assertEqual(total, 1)
        self.assertEqual(recent[0]["question"], question)
        self.assertEqual(recent[0]["feedback_type"], "解析不清楚")
        self.assertEqual(recent[0]["created_at"], feedback[2])
        self.assertTrue(self.logic["is_question_exists"](question))

        self.assertTrue(self.logic["delete_wrong_question"](question))
        conn = sqlite3.connect(self.logic["DB_PATH"])
        remaining_feedback = conn.execute("SELECT COUNT(*) FROM question_feedback").fetchone()[0]
        conn.close()
        self.assertEqual(remaining_feedback, 1)

    def test_feedback_table_is_added_to_legacy_database(self):
        legacy_path = Path(self.tempdir.name) / "legacy.sqlite"
        conn = sqlite3.connect(legacy_path)
        conn.execute("""
            CREATE TABLE wrong_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL UNIQUE,
                options TEXT NOT NULL,
                answer_index INTEGER NOT NULL,
                explanation TEXT,
                knowledge_point TEXT DEFAULT '未分类',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute(
            "INSERT INTO wrong_questions (question, options, answer_index) VALUES (?, ?, ?)",
            ("Legacy question", '["A", "B", "C", "D"]', 1),
        )
        conn.commit()
        conn.close()

        self.logic["DB_PATH"] = str(legacy_path)
        self.logic["init_db"]()
        self.assertTrue(self.logic["is_question_exists"]("Legacy question"))
        self.logic["save_question_feedback"]("Legacy question", "答案可能错误")
        conn = sqlite3.connect(legacy_path)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM question_feedback").fetchone()[0], 1)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(wrong_questions)")}
        conn.close()
        self.assertIn("subject", columns)
        self.assertIn("grade", columns)

    def test_sqlite_save_read_and_delete_uses_temp_database(self):
        save = self.logic["save_wrong_question"]
        save("Which are correct?", ["A", "B", "C", "D"], [0, 2], "Because", "Topic", "Science", "Grade 1")
        self.assertTrue(self.logic["is_question_exists"]("Which are correct?"))
        rows = self.logic["get_random_wrong_questions"](5)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["answer_index"], [0, 2])
        self.assertTrue(self.logic["delete_wrong_question"]("Which are correct?"))
        self.assertFalse(self.logic["is_question_exists"]("Which are correct?"))
        self.assertFalse(self.logic["delete_wrong_question"]("Which are correct?"))
        self.assertEqual(Path(self.logic["DB_PATH"]).parent, Path(self.tempdir.name))


if __name__ == "__main__":
    unittest.main()
