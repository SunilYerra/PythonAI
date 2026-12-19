import unittest
from types import SimpleNamespace
from unittest.mock import patch

from semiconductor_flows import MAX_REVISIONS, build_workflow, main


class FakeSearch:
    def __init__(self, results=None):
        self.results = results if results is not None else [
            {"title": "Source", "url": "https://example.com/source", "content": "Evidence"}
        ]

    def invoke(self, query):
        return {"results": self.results}


class FakeModel:
    def __init__(self):
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return SimpleNamespace(text="Grounded text")


class WorkflowTests(unittest.TestCase):
    def test_approval_produces_report_without_revision(self):
        model = FakeModel()
        with patch("builtins.input", return_value="approve"):
            result = build_workflow(model, FakeSearch()).invoke({"question": "Risks?"})
        self.assertTrue(result["approved"])
        self.assertEqual(result["analysis_attempts"], 1)
        self.assertEqual(result["report"], "Grounded text")
        self.assertEqual(len(result["sources"]), 1)

    def test_rejection_revises_analysis_with_feedback(self):
        model = FakeModel()
        with patch(
            "builtins.input",
            side_effect=["revise", "Add mitigation metrics", "approve"],
        ):
            result = build_workflow(model, FakeSearch()).invoke({"question": "Risks?"})
        self.assertEqual(result["analysis_attempts"], 2)
        self.assertIn("Add mitigation metrics", model.prompts[2][1].content)
        self.assertIn("report", result)

    def test_repeated_rejection_stops_without_a_report(self):
        model = FakeModel()
        review_inputs = ["revise", "Needs work"] * (MAX_REVISIONS + 1)
        with patch("builtins.input", side_effect=review_inputs):
            result = build_workflow(model, FakeSearch()).invoke({"question": "Risks?"})
        self.assertFalse(result["approved"])
        self.assertEqual(result["analysis_attempts"], MAX_REVISIONS + 1)
        self.assertNotIn("report", result)

    def test_invalid_decision_and_empty_feedback_are_reprompted(self):
        model = FakeModel()
        with patch(
            "builtins.input",
            side_effect=["maybe", "revise", "", "Add resilience metrics", "approve"],
        ) as review_input:
            result = build_workflow(model, FakeSearch()).invoke({"question": "Risks?"})
        self.assertTrue(result["approved"])
        self.assertEqual(result["analysis_attempts"], 2)
        self.assertEqual(review_input.call_count, 5)

    def test_no_evidence_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "no usable sources"):
            build_workflow(FakeModel(), FakeSearch([])).invoke({"question": "Risks?"})


class ConfigurationTests(unittest.TestCase):
    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key", "TAVILY_API_KEY": "test-key"}, clear=True)
    @patch("sys.argv", ["semiconductor_flows.py"])
    @patch("semiconductor_flows.build_workflow")
    @patch("semiconductor_flows.TavilySearch")
    @patch("semiconductor_flows.ChatOpenAI")
    def test_openrouter_configuration(self, model, search, build):
        build.return_value.invoke.return_value = {"approved": True, "report": "Report"}
        with patch("builtins.print"):
            self.assertEqual(main(), 0)
        model.assert_called_once_with(
            model="x-ai/grok-4.7",
            temperature=0,
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            extra_body={"provider": {"require_parameters": True}},
        )
        search.assert_called_once_with(max_results=4)
        build.assert_called_once_with(model.return_value, search.return_value)

    @patch.dict("os.environ", {"XAI_API_KEY": "old-key", "TAVILY_API_KEY": "test-key"}, clear=True)
    @patch("sys.argv", ["semiconductor_flows.py"])
    def test_old_xai_key_does_not_replace_openrouter_key(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)

if __name__ == "__main__":
    unittest.main()
