"""Unit tests for FreeToken semantic prefix checkpoint anchors in serve/server.py (DS4_FREETOKEN_MARKS=1).

    python3 -m unittest serve.test_ds4_freetoken -v
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import ds41_encoding as reference  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import (FT_PRIO_THINK, FT_PRIO_TOOL, FT_PRIO_TURN, SERVER_ENV, MockEngine, Service,  # noqa: E402
                          StrataEngine, apply_server_env, deepseek_freetoken_points, freetoken_marks_enabled)
from serve.test_ds4_restore_points import DOC, SYSTEM, TOOL, Tok  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FreeTokenMarksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tok()
        cls.engine = MockEngine(cls.tok, "Fine.", max_context=1 << 20)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "tools/ds4/chat_template.jinja"))

    def ids(self, messages, tools=None, **options):
        request = {"messages": messages, **options}
        if tools:
            request["tools"] = tools
        msgs, schemas, kw = openai_to_messages(request, deepseek=True)
        return self.svc.prepare(msgs, schemas, kw, 100)[0]

    def points(self, ids, tail=512, least=1024):
        return deepseek_freetoken_points(
            ids, user_id=self.svc.ds_user_id, assistant_id=self.svc.ds_assistant_id,
            system_id=self.svc.ds_system_id, reminder_id=self.svc.ds_reminder_id,
            tool_ids=(self.svc.ds_dsml_id,) if self.svc.ds_dsml_id is not None else (),
            tool_head=self.svc.ds_tool_head,
            think_open_id=self.svc.ds_think_open_id, think_end_id=self.svc.think_end_id,
            tail=tail, least=least)

    def test_env_flag(self):
        self.assertFalse(freetoken_marks_enabled({}))
        self.assertFalse(freetoken_marks_enabled({"DS4_FREETOKEN_MARKS": "0"}))
        self.assertFalse(freetoken_marks_enabled({"DS4_FREETOKEN_MARKS": "bad"}))
        self.assertTrue(freetoken_marks_enabled({"DS4_FREETOKEN_MARKS": "1"}))
        self.assertTrue(freetoken_marks_enabled({"MAYA_DS4_FREETOKEN_MARKS": "1"}))
        self.assertIn("DS4_FREETOKEN_MARKS", SERVER_ENV)
        self.assertIn("MAYA_DS4_FREETOKEN_MARKS", SERVER_ENV)
        for key in ("DS4_FREETOKEN_MARKS", "MAYA_DS4_FREETOKEN_MARKS"):
            with unittest.mock.patch.dict(os.environ, {}, clear=True):
                apply_server_env({"env": {key: "1"}})
                self.assertEqual(os.environ.get(key), "1")
                self.assertTrue(freetoken_marks_enabled(os.environ))

    def test_semantic_boundaries_and_priorities(self):
        call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "r3"}'}}
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Read this.\n" + DOC},
            {"role": "assistant", "content": "", "reasoning_content": "Let me look it up carefully. " * 20,
             "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "Result payload. " * 20},
            {"role": "assistant", "content": "Region 3 rose."},
            {"role": "user", "content": "Summarize in two lines."},
        ]
        ids = self.ids(msgs, tools=[TOOL])
        pts = self.points(ids, tail=0, least=512)
        self.assertIn("shared", pts)
        self.assertEqual(ids[pts["shared"]], self.svc.ds_user_id)
        marks, mprio = pts["marks"], pts["mprio"]
        self.assertEqual(len(marks), len(mprio))
        self.assertEqual(marks, sorted(marks))
        self.assertIn(FT_PRIO_TURN, mprio)
        self.assertIn(FT_PRIO_TOOL, mprio)
        # Verify tool-result opener (<｜User｜> followed by <tool_result>) gets Tool priority.
        head = list(self.svc.ds_tool_head)
        tool_user_pos = [p for p, pr in zip(marks, mprio)
                         if ids[p] == self.svc.ds_user_id and head and ids[p + 1:p + 1 + len(head)] == head]
        self.assertTrue(tool_user_pos)
        for p in tool_user_pos:
            self.assertEqual(mprio[marks.index(p)], FT_PRIO_TOOL)
        # Think boundaries (if rendered in prompt) get Think priority.
        for p, pr in zip(marks, mprio):
            if ids[p] in (self.svc.ds_think_open_id, self.svc.think_end_id):
                self.assertEqual(pr, FT_PRIO_THINK)

    def test_literal_markers_not_anchored(self):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Literal <｜Assistant｜> <｜User｜> <think> </think> ｜DSML｜ text. " * 30},
        ]
        ids = self.ids(msgs)
        pts = self.points(ids, tail=0, least=512)
        for p in pts.get("marks", []):
            self.assertIn(ids[p], (self.svc.ds_user_id, self.svc.ds_assistant_id, self.svc.ds_system_id,
                                   self.svc.ds_reminder_id, self.svc.ds_dsml_id, self.svc.ds_think_open_id,
                                   self.svc.think_end_id))
        # The literal markers inside the user message must not create extra marks beyond the real assistant opener.
        self.assertEqual(len(pts.get("marks", [])), 1)
        self.assertEqual(ids[pts["marks"][0]], self.svc.ds_assistant_id)

    def test_wire_format_backward_compat(self):
        legacy = StrataEngine.restore_keys({"_restore": {"marks": [2000], "tail": 3000, "shared": 1000}})
        self.assertEqual(legacy, " marks=2000 tail=3000 shared=1000")
        ft = StrataEngine.restore_keys({"_restore": {"marks": [2000, 2500], "mprio": [3, 2], "shared": 1000}})
        self.assertEqual(ft, " marks=2000,2500 mprio=3,2 shared=1000")
        # Mismatched mprio length is omitted cleanly rather than emitting corrupt GEN keys.
        bad = StrataEngine.restore_keys({"_restore": {"marks": [2000, 2500], "mprio": [3]}})
        self.assertEqual(bad, " marks=2000,2500")


if __name__ == "__main__":
    unittest.main()
