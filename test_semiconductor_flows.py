import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from semiconductor_flows import ChatOpenAI, Critique, MAX_REVISIONS, build_workflow, main


class FakeSearch:
    def __init__(self, results=None):
        self.results = results if results is not None else [
            {"title": "Source", "url": "https://example.com/source", "content": "Evidence"}
        ]

    def invoke(self, query):
        return {"results": self.results}


class FakeModel:
    def __init__(self, reviews):
        self.reviews = iter(reviews)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return SimpleNamespace(text="Grounded text")

class ReviewModel(FakeModel):
    def with_structured_output(self, schema):
        parent = self

        class Reviewer:
            def invoke(self, messages):
                return next(parent.reviews)

        return Reviewer()


class WorkflowTests(unittest.TestCase):
    def test_approval_produces_report_without_revision(self):
        model = ReviewModel([Critique(approved=True, feedback="Ready")])
        result = build_workflow(model, FakeSearch()).invoke({"question": "Risks?"})
        self.assertTrue(result["approved"])
        self.assertEqual(result["analysis_attempts"], 1)
        self.assertEqual(result["report"], "Grounded text")
        self.assertEqual(len(result["sources"]), 1)

    def test_rejection_revises_analysis_with_feedback(self):
        model = ReviewModel([
            Critique(approved=False, feedback="Add mitigation metrics"),
            Critique(approved=True, feedback="Ready"),
        ])
        result = build_workflow(model, FakeSearch()).invoke({"question": "Risks?"})
        self.assertEqual(result["analysis_attempts"], 2)
        self.assertIn("Add mitigation metrics", model.prompts[2][1].content)
        self.assertIn("report", result)

    def test_repeated_rejection_stops_without_a_report(self):
        model = ReviewModel([
            Critique(approved=False, feedback="Needs work")
            for _ in range(MAX_REVISIONS + 1)
        ])
        result = build_workflow(model, FakeSearch()).invoke({"question": "Risks?"})
        self.assertFalse(result["approved"])
        self.assertEqual(result["analysis_attempts"], MAX_REVISIONS + 1)
        self.assertNotIn("report", result)

    def test_no_evidence_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "no usable sources"):
            build_workflow(ReviewModel([]), FakeSearch([])).invoke({"question": "Risks?"})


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

    def test_structured_review_request_routes_through_openrouter(self):
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, json={
                "choices": [{
                    "message": {"role": "assistant", "content": '{"approved": true, "feedback": "Ready"}'},
                    "finish_reason": "stop",
                }],
            })

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            model = ChatOpenAI(
                model="x-ai/grok-4.7",
                api_key="test-key",
                base_url="https://openrouter.ai/api/v1",
                extra_body={"provider": {"require_parameters": True}},
                http_client=client,
            )
            review = model.with_structured_output(Critique).invoke("Review this analysis")
        self.assertEqual(review, Critique(approved=True, feedback="Ready"))
        self.assertEqual(str(requests[0].url), "https://openrouter.ai/api/v1/chat/completions")
        payload = json.loads(requests[0].content)
        self.assertEqual(payload["model"], "x-ai/grok-4.7")
        self.assertEqual(payload["provider"], {"require_parameters": True})
        self.assertEqual(payload["response_format"]["type"], "json_schema")


if __name__ == "__main__":
    unittest.main()
