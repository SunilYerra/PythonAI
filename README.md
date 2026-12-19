# semiconductor_flows

This example uses four LangGraph nodes:

`Researcher -> Analyst -> Human Reviewer -> Report`

```mermaid
flowchart TD
    Start([Start: sourcing question]) --> Researcher["Researcher: collect and summarize evidence"]
    Researcher --> Analyst["Analyst: assess risks and sourcing strategy"]
    Analyst --> HumanReviewer["Human reviewer: review analysis"]
    HumanReviewer --> Approved{Approved?}
    Approved -->|Yes| Report["Report: create client report"]
    Report --> End([End])
    Approved -->|No| Revise{Revisions remaining?}
    Revise -->|Yes: send feedback| Analyst
    Revise -->|No| Stop["Stop: no client report"]
    Stop --> End
    Researcher -. "Three search queries" .-> Tavily["Tavily Search"]
    Tavily -. "Snippets and URLs" .-> Researcher
    Researcher -. "Summarize evidence" .-> OpenRouter["OpenRouter: Grok model"]
    Analyst -. "Generate analysis" .-> OpenRouter
    Critic -. "Structured review" .-> OpenRouter
    Report -. "Write report" .-> OpenRouter
```

The researcher searches for current evidence and summarizes it with source URLs.
After each draft, the workflow displays the analysis and asks a human to approve it
or request revisions with feedback. The analyst gets up to two revisions after the
initial draft. If the human reviewer still rejects it, the workflow exits with an
error and does not produce a client report.

## Run (PowerShell)

Python 3.11 or later and OpenRouter and Tavily API keys are required. Create an
OpenRouter API key in [OpenRouter](https://openrouter.ai/keys) and a Tavily API key in
the [Tavily dashboard](https://app.tavily.com/).

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:OPENROUTER_API_KEY = "your-key"
$env:TAVILY_API_KEY = "your-key"
.\.venv\Scripts\python .\semiconductor_flows.py
```

Optionally pass `--question "Your sourcing question"` and `--model MODEL_NAME`,
or set `OPENROUTER_MODEL`. The default model is `x-ai/grok-4.7`; choose a model
and provider that support structured outputs. To run directly in the
VS Code PowerShell terminal after setting the keys above, use:

```powershell
.\.venv\Scripts\python .\semiconductor_flows.py
```

Run the offline graph tests with:

```powershell
.\.venv\Scripts\python -m unittest test_semiconductor_flows
```

The client question is sent to Tavily and OpenRouter (and its selected model
provider), and search snippets are sent to OpenRouter and the model provider.
Use this example only with data you are authorized to share with those
providers. Search and model requests may incur charges. The critic is an LLM,
not a guarantee of accuracy: verify citations, their relevance and freshness,
and the final report before client use. Search snippets may omit important
context; this example does not retrieve or independently verify full sources.
