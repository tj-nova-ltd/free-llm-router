<p align="center"><img src="./assets/banner.png" alt="free-llm-router banner" width="100%" /></p>

# free-llm-router

[![CI](https://github.com/tj-nova-ltd/free-llm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/tj-nova-ltd/free-llm-router/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/llm-cooldown-router.svg)](https://pypi.org/project/llm-cooldown-router/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Stop paying for rate-limited dev loops. Turn free LLM API tiers into one resilient OpenAI-compatible endpoint.**

`free-llm-router` is a small, zero-dependency Python 3.10+ HTTP router and CLI. It discovers whichever free-tier API keys are present, chooses a task-oriented model, and fails over when a provider hits a burst, daily, monthly, server, or timeout limit.

## What it does

- One local `POST /v1/chat/completions` endpoint for Cursor, Cline, Continue, LangChain, and OpenAI-compatible clients.
- Virtual tiers: `auto`, `fast`, `reason`, `code`, and `vision`.
- Built-in catalog for NVIDIA NIM, Groq, OpenRouter `:free`, Google Gemini AI Studio, Cohere, and Cerebras.
- Custom OpenAI-compatible providers through `FREE_LLM_ROUTER_CONFIG`.
- Thread-safe cooldown state with optional JSON persistence.
- Standard-library runtime only: no third-party runtime dependencies, no SDK lock-in.
- Streaming SSE pass-through and response provenance headers.

## Free-tier providers

| Provider | Key variable | Public signup | Compatibility endpoint |
| --- | --- | --- | --- |
| NVIDIA NIM | `NVIDIA_API_KEY` | [build.nvidia.com](https://build.nvidia.com/) | `integrate.api.nvidia.com/v1` |
| Groq | `GROQ_API_KEY` | [console.groq.com](https://console.groq.com/) | `api.groq.com/openai/v1` |
| OpenRouter | `OPENROUTER_API_KEY` | [openrouter.ai/keys](https://openrouter.ai/keys) | `openrouter.ai/api/v1` |
| Google Gemini | `GEMINI_API_KEY` | [aistudio.google.com](https://aistudio.google.com/apikey) | Gemini OpenAI compatibility API |
| Cohere | `COHERE_API_KEY` | [dashboard.cohere.com](https://dashboard.cohere.com/) | Cohere compatibility API |
| Cerebras | `CEREBRAS_API_KEY` | [cloud.cerebras.ai](https://cloud.cerebras.ai/) | `api.cerebras.ai/v1` |

Free-tier model names and quotas change. The built-in catalog is intentionally editable through a custom JSON file, so the router does not need a release for every upstream model change.

## 30-second quickstart

```bash
git clone https://github.com/tj-nova-ltd/free-llm-router.git
cd free-llm-router
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install .

export GROQ_API_KEY="gsk_..."  # add any supported key(s)
free-llm-router models
free-llm-router serve
```

The router listens on `http://127.0.0.1:8787`. Check it with:

```bash
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/v1/models
curl http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fast","messages":[{"role":"user","content":"Say hello"}]}'
```

## OpenAI SDK drop-in

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local-router")
answer = client.chat.completions.create(
    model="code",
    messages=[{"role": "user", "content": "Explain this function"}],
)
print(answer.choices[0].message.content)
```

Cursor, Cline, Continue, and LangChain can use the same base URL. Set the API key to any placeholder unless `ROUTER_API_KEY` is enabled.

## CLI

```bash
free-llm-router doctor --json
free-llm-router ask "Summarize this error" --tier reason
free-llm-router ask "Describe this image" --tier vision --image ./diagram.png
free-llm-router models
```

## Custom providers

```json
{
  "providers": [
    {
      "name": "my-local-model",
      "base_url": "http://127.0.0.1:11434/v1",
      "api_key_env": "LOCAL_LLM_API_KEY",
      "models": {
        "fast": ["my-model"],
        "code": ["my-coder"]
      }
    }
  ]
}
```

Point `FREE_LLM_ROUTER_CONFIG` at the file. A provider may also contain an `api_key` field for a user-owned, access-controlled config file; environment variables are preferred for shared machines.

## Cooldown behavior

| Signal | Cooldown |
| --- | ---: |
| `429` + `Retry-After` | exact header value |
| burst / RPM `429` | 60 seconds |
| daily / RPD exhaustion | 8 hours |
| monthly / credit exhaustion / `402` | 72 hours |
| `401` / `403` | provider marked unhealthy |
| `5xx` / timeout | exponential short backoff, capped at 120 seconds |

Add `FREE_LLM_ROUTER_STATE_FILE=./router-state.json` to persist this state between restarts. Set `ROUTER_API_KEY` before binding the server to a LAN or container interface.

## Architecture

```mermaid
flowchart LR
  Client[OpenAI SDK / Cursor / Cline] --> API[free-llm-router :8787]
  API --> Router[Task router]
  Router --> Cooldown[Thread-safe cooldown tracker]
  Router --> NVIDIA[NVIDIA NIM]
  Router --> Groq[Groq]
  Router --> OR[OpenRouter free]
  Router --> Gemini[Gemini]
  Router --> Cohere[Cohere]
  Router --> Cerebras[Cerebras]
  Cooldown --> Router
```

For a live view of model availability and upstream status, see the companion at [t-j.live](https://t-j.live/).

## Development

```bash
python -m unittest discover -s tests -v
PYTHONPATH=src python -m free_llm_router models
```

The test suite uses only a local mock HTTP server and never needs provider credentials or external network access.

## License

MIT © 2026 TJ NOVA LTD.
