# HOWTO: Miscellaneous Utilities (`9-misc/`)

This directory contains standalone helper scripts that complement the main **ThereminQ-Autoresearch** pipelines (`autoresearch-rsi-onefile.py` and `autoresearch-core-onefile.py`). Most scripts talk to locally hosted OpenAI-compatible `llama-server` instances (see [`0-build/`](../0-build) and [`1-runinfra/`](../1-runinfra)), with one opt-in gateway for routing OpenAI-compatible traffic to the Google Gemini API.

| Script | Purpose | Default Endpoint(s) |
|---|---|---|
| [`deep-local-research.py`](deep-local-research.py) | Local two-model web researcher: plans DuckDuckGo searches, scrapes HTML/PDF sources, drafts a synthesis, edits/verifies it, and saves a PDF report | Orchestrator: `localhost:8033`<br>Reasoner: `localhost:9931` |
| [`git-compare-and-merge.py`](git-compare-and-merge.py) | AI-assisted Git merge conflict resolver using a Reasoner + Orchestrator pipeline on an isolated branch | Orchestrator: `192.168.2.134:8033`<br>Reasoner: `192.168.2.137:8033` |
| [`local-discord-bot.py`](local-discord-bot.py) | Lightweight Discord bot that answers `@mention` prompts using a local `llama-server` | Local LLM: `127.0.0.1:8033` |
| [`openai2gemini.py`](openai2gemini.py) | Single-file, multi-lane OpenAI-compatible API gateway routing to the Google Gemini API | Listeners: `127.0.0.1:9931`, `9932`, `9933` |

---

## 1. HOWTO: Run Deep Local Web Research (`deep-local-research.py`)

`deep-local-research.py` turns two local OpenAI-compatible LLM endpoints into a multi-stage research assistant:

1. **Plan & Scrape (Orchestrator):** Uses function calling (`perform_web_search`) to issue DuckDuckGo queries (`ddgs`), skips video/social domains (`youtube.com`, `youtu.be`, `vimeo.com`, `tiktok.com`, `instagram.com`), and deep-reads up to 4 HTML or PDF pages per query (15,000 chars/page, capped at `MAX_CONTEXT_CHARS` total). If `pypdf` is not installed, `arxiv.org/pdf/...` links are automatically rewritten to `arxiv.org/abs/...`.
2. **Draft Synthesis (Reasoner):** Streams a detailed draft from the reasoning model (answer tokens go to `stdout`, any `reasoning_content` tokens go to `stderr`). If the Reasoner returns empty output, the Orchestrator falls back to writing the report directly from the scraped facts.
3. **Final Edit (Orchestrator):** Streams a polished final report in either `format` (copy-edit only) or `verify` (cross-check claims against scraped facts) mode.
4. **PDF Export:** Writes the final document to `<sanitized_query>.pdf` in the current working directory.

> **Local-only security guard:** Because the script uses `api_key="not-needed"`, `secure_local_endpoint()` validates both `ORCHESTRATOR_URL` and `REASONING_URL` and refuses to start if either points to a non-local / public host (only `localhost`, loopback, private, and unspecified IPs are permitted).

### Prerequisites

Install the Python dependencies (and optionally `pypdf` for reading PDF search results):

```bash
python3 -m pip install openai requests beautifulsoup4 ddgs fpdf2 pypdf
```

For Unicode characters (Greek letters, math symbols) and `**bold**` Markdown rendering in the generated PDF, ensure the DejaVu TrueType fonts are installed (on Debian/Ubuntu: `sudo apt-get install fonts-dejavu-core`). Without them, the script falls back to `helvetica` (latin-1).

Start your two local OpenAI-compatible servers (default ports `8033` for the orchestrator and `9931` for the reasoner).

### Step-by-Step Usage

1. **Run a custom research query:**
   ```bash
   python3 9-misc/deep-local-research.py "Compare Vulkan vs CUDA backends in llama.cpp for MoE models"
   ```

2. **Run with the built-in test prompt (no arguments):**
   ```bash
   python3 9-misc/deep-local-research.py
   ```

3. **Enable thinking tokens and fact-verification mode:**
   ```bash
   REASONER_THINKING=1 EDITOR_MODE=verify \
     python3 9-misc/deep-local-research.py "Latest benchmarks on Qwen3 quantization"
   ```

4. **Point to custom local endpoints or models:**
   ```bash
   ORCHESTRATOR_URL="http://localhost:8033/v1" \
   ORCHESTRATOR_MODEL="nemotron-orchestrator-8b" \
   REASONING_URL="http://localhost:9931/v1" \
   REASONING_MODEL="qwen-3.5-35b" \
     python3 9-misc/deep-local-research.py "Your topic here"
   ```

5. **Inspect the output:** The PDF is saved in your current working directory using a sanitized version of the query (up to 50 characters, e.g. `Latest_benchmarks_on_Qwen3_quantization.pdf`).

### Configuration Reference

| Environment Variable | Default | Description |
|---|---|---|
| `ORCHESTRATOR_URL` | `http://localhost:8033/v1` | Local/private endpoint for tool planning and final editing |
| `REASONING_URL` | `http://localhost:9931/v1` | Local/private endpoint for drafting the research synthesis |
| `ORCHESTRATOR_MODEL` | `nemotron-orchestrator-8b` | Model name sent to `ORCHESTRATOR_URL` |
| `REASONING_MODEL` | `qwen-3.5-35b` | Model name sent to `REASONING_URL` |
| `MAX_CONTEXT_CHARS` | `60000` | Total character budget across all scraped web pages |
| `REASONER_MAX_TOKENS` | `4096` | `max_tokens` passed to the reasoning model |
| `REASONER_THINKING` | `0` | Set to `1` to enable `enable_thinking` in `chat_template_kwargs` |
| `EDITOR_MODE` | `format` | `format` (copy-edit structure/clarity) or `verify` (check claims against facts) |
| `PDF_FONT` | `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf` | Regular Unicode TTF font path for `fpdf2` |
| `PDF_FONT_BOLD` | `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf` | Bold Unicode TTF font path for `fpdf2` |

---

## 2. HOWTO: Resolve Git Merge Conflicts with Local LLMs (`git-compare-and-merge.py`)

`git-compare-and-merge.py` automates Git merge conflict resolution using a two-stage LLM review flow while keeping your original target branch untouched:

1. Creates an isolated branch named `ai-merge-<source>-into-<target>` (replacing `/` with `-`).
2. Finds every conflicted file (`git diff --name-only --diff-filter=U`) containing standard Git conflict markers (`<<<<<<<` / `=======`).
3. **Stage A (Reasoner):** Drafts a merged version of the file (`qwen-3.5-35b`, `max_tokens=8192`).
4. **Stage B (Orchestrator):** Verifies syntactic sanity and ensures no conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`) remain (`nemotron-orchestrator-8b`), stripping any stray Markdown code fences.
5. Stages resolved files (`git add`). If every conflicted file succeeds, it creates a merge commit automatically; otherwise it leaves the repository in a merging state so you can finish the remaining files manually.

### Prerequisites

- `git` on `PATH` (run the script from inside the target Git repository).
- Python package:
  ```bash
  python3 -m pip install openai
  ```
- Two OpenAI-compatible local/LAN LLM servers.

> **Note on defaults:** `ORCHESTRATOR_URL` defaults to `http://192.168.2.134:8033/v1` and `REASONING_URL` defaults to `http://192.168.2.137:8033/v1`. Override both with environment variables if your servers run on `localhost` or different hosts. Model names (`qwen-3.5-35b` and `nemotron-orchestrator-8b`) are set inside `resolve_file_with_ai()` and can be edited there if your servers require specific model IDs.

### Step-by-Step Usage

First, export your endpoint URLs:

```bash
export ORCHESTRATOR_URL="http://localhost:8033/v1"
export REASONING_URL="http://localhost:9931/v1"
```

#### Option A: List local branches first

```bash
python3 /path/to/9-misc/git-compare-and-merge.py --scan
# or: -s
```

#### Option B: Start and resolve a merge between two branches

Make sure your working tree is clean (`git status` shows no uncommitted changes), then pass `<target_branch> <source_branch>`:

```bash
python3 /path/to/9-misc/git-compare-and-merge.py main feature/my-branch
```

This checks out `main`, branches off to `ai-merge-feature-my-branch-into-main`, merges `feature/my-branch`, resolves conflicts, and commits the result on the isolated branch.

#### Option C: Fix an already-conflicted merge in progress

If you already ran `git merge ...` and hit conflicts, run the script with **no arguments**:

```bash
python3 /path/to/9-misc/git-compare-and-merge.py
```

The script reads `.git/MERGE_HEAD` and `.git/MERGE_MSG` to detect the active merge, attempts to shift the conflicted state onto `ai-merge-<source>-into-<target>`, and resolves the conflicted files.

#### Review before accepting

Always inspect the AI-generated merge before fast-forwarding or merging it into your main branch:

```bash
git diff main..ai-merge-feature-my-branch-into-main
```

### Configuration Reference

| Environment Variable | Default | Description |
|---|---|---|
| `ORCHESTRATOR_URL` | `http://192.168.2.134:8033/v1` | Endpoint for the verification / cleanup pass |
| `REASONING_URL` | `http://192.168.2.137:8033/v1` | Endpoint for drafting conflict resolutions |

---

## 3. HOWTO: Run a Local LLM Discord Bot (`local-discord-bot.py`)

`local-discord-bot.py` connects a Discord bot to a local `llama-server` instance. Whenever a user `@mentions` the bot in a channel, the bot displays the typing indicator, strips its own mention tag, queries `http://127.0.0.1:8033/v1/chat/completions` in a worker thread (`asyncio.to_thread` so Discord's event loop never blocks), and replies directly to the message.

### Prerequisites

1. **Install Python dependencies:**
   ```bash
   python3 -m pip install discord.py requests
   ```
2. **Create and configure a Discord Bot:**
   - Open the [Discord Developer Portal](https://discord.com/developers/applications) and create an application.
   - Under **Bot**, enable **Message Content Intent** (required by `intents.message_content = True`).
   - Copy the bot token.
   - Under **OAuth2 -> URL Generator**, select the `bot` scope with **Send Messages** and **Read Message History** permissions, and invite the bot to your server.
3. **Start a local `llama-server`** listening on port `8033` (for example using a worker launch script in [`1-runinfra/`](../1-runinfra)).

### Step-by-Step Usage

1. Export your bot token and launch the script:
   ```bash
   export DISCORD_BOT_TOKEN="your-discord-bot-token"
   python3 9-misc/local-discord-bot.py
   ```
2. In any channel the bot can read, mention it:
   ```text
   @ThereminQ-bot Explain how speculative decoding works in 3 sentences.
   ```
3. If `llama-server` is not reachable on port `8033`, the bot replies with an offline notice instead of crashing.

### Customization Notes

Edit `query_local_llm()` inside [`local-discord-bot.py`](local-discord-bot.py) to adjust:
- `url`: defaults to `http://127.0.0.1:8033/v1/chat/completions`
- `system` prompt: customize the bot's persona and style
- `temperature` (`0.7`) and `max_tokens` (`500` — keep this modest so replies stay under Discord's 2,000-character message limit)

---

## 4. HOWTO: Route OpenAI Clients to Google Gemini (`openai2gemini.py`)

`openai2gemini.py` (`gemini-openai-gateway`) is a self-contained, single-file FastAPI + Uvicorn gateway that exposes an OpenAI-compatible API (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`, `/v1/models/{model_id}`, plus `GET /health`) and routes requests to the Google Gemini API.

It is the opt-in exception to ThereminQ's local-only default and can stand in for any tier of `autoresearch-rsi-onefile.py` (or any standard OpenAI SDK client).

> **Privacy notice:** Requests sent through `openai2gemini.py` are transmitted to Google's Gemini API (or whatever `gemini_base_url` you configure). Do not route confidential codebases or data through it unless permitted.

### Key Capabilities

- **Multi-lane architecture:** Opens **3 independent listeners ("lanes") by default** on `127.0.0.1` ports `9931`, `9932`, and `9933` — directly matching the RSI pipeline's two worker ports (`9931`, `9932`) and apex port (`9933`). Each lane maintains its own HTTP connection pool, thought-signature LRU cache (20,000 entries), and retry/backoff state.
- **Two upstream modes:**
  - `native` *(default)*: Full translation to `generateContent` / `streamGenerateContent?alt=sse` / `batchEmbedContents` — supports streaming, multimodal content (`image_url`, `input_audio`, `file`), tool calls, JSON Schema sanitization (`schema_mode: sanitize` or raw `jsonschema`), structured outputs (`response_format`), reasoning effort (`thinkingLevel` / `thinkingBudget`), `reasoning_content`, Gemini 3 thought-signature round-tripping, per-model quirks (`model_quirks`), and a Gemini escape hatch (`extra_body={"gemini": {...}}`).
  - `openai`: Minimal pass-through to `<gemini_base_url>/v1beta/openai/...` (rewrites model name and auth only).
- **Resilient retries:** Automatically waits out upstream `429` and `503` errors using Gemini's requested delay (`RetryInfo.retryDelay`, `Retry-After`, or error text) up to `retry_max_attempts` (`5`) and `retry_max_wait` (`120s`). Delays exceeding `retry_max_wait` (such as an exhausted daily quota) are returned immediately with a `Retry-After` header.
- **Safe by default:** Listens on `127.0.0.1` only. Binding a non-loopback address (e.g. `0.0.0.0` in a container) is refused unless `client_api_keys`, `passthrough_client_key: true`, or `allow_public_without_auth: true` is configured. Remote `image_url` fetching blocks private/loopback IPs (`media_block_private_hosts: true`) and enforces a 20 MB cap.

### Prerequisites

Requires **Python >= 3.10** and a Google Gemini API key (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).

Install dependencies via `pip`, or run directly with `uv` (the script includes inline PEP 723 dependency metadata):

```bash
# Option 1: pip
python3 -m pip install "fastapi>=0.110" "uvicorn[standard]>=0.29" "httpx[socks]>=0.27" "pyyaml>=6.0"

# Option 2: uv (installs dependencies automatically)
uv run 9-misc/openai2gemini.py --help
```

### Step-by-Step Usage

#### 1. Quick start (3 lanes on ports 9931, 9932, 9933)

```bash
export GEMINI_API_KEY="your-gemini-api-key"
python3 9-misc/openai2gemini.py
# or: uv run 9-misc/openai2gemini.py
```

Verify a lane is healthy:

```bash
curl http://127.0.0.1:9931/health
```

Point any OpenAI Python client at a lane:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9931/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[{"role": "user", "content": "Hello from ThereminQ!"}],
)
print(resp.choices[0].message.content)
```

#### 2. Pin different models per port (e.g., for `autoresearch-rsi-onefile.py`)

By default, every chat lane forces `force_model: gemini-3.5-flash-lite`. You can assign distinct models per lane (by index or by `PORT=MODEL`) from the CLI:

```bash
# Fast workers on 9931 & 9932, stronger apex on 9933
python3 9-misc/openai2gemini.py \
  --models gemini-3.5-flash-lite,gemini-3.5-flash-lite,gemini-3.1-pro

# Pin only port 9933 (other ports keep the global force_model)
python3 9-misc/openai2gemini.py --models 9933=gemini-3.1-pro

# Replace only the apex tier on port 9933 (keep local llama-server on 9931/9932)
python3 9-misc/openai2gemini.py --ports 9933 --models 9933=gemini-3.1-pro

# Launch 8 consecutive lanes (9931..9938) with round-robin API keys
GW_GEMINI_API_KEYS="key-a,key-b" python3 9-misc/openai2gemini.py -n 8
```

Then run the RSI pipeline in another terminal without changing any pipeline flags:

```bash
python3 autoresearch-rsi-onefile.py -f 8-workdir/testprompt.txt
```

> **Note:** To honour whatever `model` name the client requests instead of forcing a single model, set `GW_FORCE_MODEL=""` (or `force_model: ""` in YAML). Embeddings are never forced.

#### 3. Generate and use an annotated YAML configuration file

```bash
python3 9-misc/openai2gemini.py --print-config > gateway.yaml
# Edit gateway.yaml as needed, then run:
python3 9-misc/openai2gemini.py -c gateway.yaml
```

You can also pass the config path via `GW_CONFIG=gateway.yaml`.

#### 4. Use an outbound proxy or expose behind a reverse proxy

```bash
# Route outbound Gemini traffic through a SOCKS5 proxy and require a client key
GW_LISTEN_HOST=0.0.0.0 \
GW_CLIENT_API_KEYS="sk-local-secret" \
GW_OUTBOUND_PROXY="socks5://127.0.0.1:1080" \
GW_NO_PROXY="localhost,*.lan" \
  python3 9-misc/openai2gemini.py
```

When serving behind nginx, disable response buffering (`proxy_buffering off;`), raise `proxy_read_timeout` (e.g. `600s`), and set `root_path` if nginx strips a URL prefix.

#### 5. Pass Gemini-specific features via the escape hatch

In `native` mode, pass a `gemini` object (`extra_body={"gemini": {...}}` in the OpenAI SDK) to forward native fields such as Google Search grounding, `safetySettings`, `thinkingConfig`, `cachedContent`, or embedding `taskType`:

```python
resp = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[{"role": "user", "content": "What happened in fusion research today?"}],
    extra_body={"gemini": {"tools": [{"googleSearch": {}}]}},
)
```

### CLI Options Reference

| Flag | Description |
|---|---|
| `-c PATH`, `--config PATH` | Load settings from a YAML config file (or set `GW_CONFIG`) |
| `-n N`, `--port-count N` | Number of lanes on consecutive ports starting at `listen_port` (default: `3`) |
| `-p P1,P2,...`, `--ports P1,P2,...` | Explicit comma-separated list of listening ports (overrides `-n`) |
| `-m M1,M2,...`, `--models M1,M2,...` | Pin model per lane by index (`M1,,M3` skips lane 1) or by port (`9933=gemini-3.1-pro`) |
| `--print-config` | Print the full annotated example YAML configuration and exit |

### Common Environment Variables (`GW_<KEY>`)

Every configuration key in `--print-config` can be overridden with `GW_<KEY_UPPERCASE>` (lists accept comma-separated values or JSON arrays; mappings accept JSON objects):

| Environment Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | *(unset)* | Upstream Gemini API key (checked in order) |
| `GW_CONFIG` | *(unset)* | Path to YAML configuration file |
| `GW_LISTEN_HOST` | `127.0.0.1` | Bind address (`0.0.0.0` requires client auth or `GW_ALLOW_PUBLIC_WITHOUT_AUTH=true`) |
| `GW_LISTEN_PORT` | `9931` | First listening port |
| `GW_LISTEN_PORT_COUNT` | `3` | Number of consecutive lane ports |
| `GW_LISTEN_PORTS` | `[]` | Explicit port list (overrides `GW_LISTEN_PORT` / `GW_LISTEN_PORT_COUNT`) |
| `GW_FORCE_MODEL` | `gemini-3.5-flash-lite` | Override model for all chat requests (`""` honours client model) |
| `GW_LANE_MODELS` | `[]` | Per-lane models (comma list, `PORT=MODEL`, or JSON) |
| `GW_MODEL_ALIASES` | `{}` | JSON map of client model names to Gemini models (e.g. `'{"gpt-4o":"gemini-3.1-pro"}'`) |
| `GW_GEMINI_API_KEYS` | `[]` | Multiple Gemini keys assigned round-robin across lanes |
| `GW_CLIENT_API_KEYS` | `[]` | Require clients to authenticate with `Authorization: Bearer <key>` |
| `GW_PASSTHROUGH_CLIENT_KEY` | `false` | Multi-tenant mode: forward each client's Bearer token as its Gemini API key |
| `GW_UPSTREAM_MODE` | `native` | `native` (full translation) or `openai` (pass-through to `/v1beta/openai`) |
| `GW_AUTH_MODE` | `header` | Upstream auth style: `header`, `bearer`, `query`, or `none` |
| `GW_OUTBOUND_PROXY` | `""` | Outbound HTTP/HTTPS/SOCKS5 proxy URL |
| `GW_ROUTE_PREFIXES` | `["/v1"]` | Inbound path prefixes (e.g. `/v1,/openai/v1,/`) |
| `GW_INCLUDE_THOUGHTS` | `false` | Return Gemini thought summaries as `reasoning_content` |
| `GW_RETRY_MAX_ATTEMPTS` | `5` | Retries on `429` / `503` (`0` disables retries) |
| `GW_RETRY_MAX_WAIT` | `120.0` | Maximum delay (seconds) to wait out before returning `429`/`503` to the client |
| `GW_LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Troubleshooting Quick Reference

- **Port already in use:** Do not run `llama-server` and `openai2gemini.py` on the same port (`9931`–`9933`). Use `--ports` to pick free ports or stop conflicting local servers first.
- **`SECURITY HALT` in `deep-local-research.py`:** `ORCHESTRATOR_URL` or `REASONING_URL` resolved to a public address. Point them to `localhost` or a private LAN IP.
- **`ConnectionError` in `local-discord-bot.py` or `git-compare-and-merge.py`:** Verify your local `llama-server` is running on the configured host/port (and for `git-compare-and-merge.py`, make sure you overrode the default `192.168.2.x` LAN IPs if running locally).
- **Gateway refuses to start on `0.0.0.0`:** Set `GW_CLIENT_API_KEYS`, `GW_PASSTHROUGH_CLIENT_KEY=true`, or (only on a trusted private network) `GW_ALLOW_PUBLIC_WITHOUT_AUTH=true`.
- **Client times out during Gemini `429`/`503` retries:** Ensure your client timeout exceeds `retry_max_wait` (default `120s`), or lower `GW_RETRY_MAX_WAIT` / set `GW_RETRY_MAX_ATTEMPTS=0`.
