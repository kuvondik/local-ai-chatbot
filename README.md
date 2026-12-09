# Local AI Chatbot

A private chat app for models running on your own machine. It is built with
[Streamlit](https://streamlit.io) and [LangChain](https://www.langchain.com),
and talks to a local [Ollama](https://ollama.com) server. Nothing leaves your
computer.

## Features

- Streams replies as they are generated, with a "Thinking" / "Reasoning" indicator until the first words arrive
- Pick any model installed in Ollama from the message box
- Settings dialog for temperature, context size and system prompt, with a reset to your `.env` defaults
- Chat history in the sidebar, grouped by date (Today, Yesterday, Previous 7 days, …), with rename and delete
- Chats are saved as plain JSON files on disk, one file per conversation
- Optional reasoning mode for models that support "thinking"

## Requirements

- Python 3.14 or newer
- [Ollama](https://ollama.com/download), running locally or on a machine you can reach
- At least one model pulled in Ollama

## Getting started

1. **Install Ollama and pull a model.** Use the model you set as
   `CHATBOT_DEFAULT_MODEL`, or any other:

   ```bash
   ollama pull gemma4:e4b-mlx
   ```

2. **Clone the repository and install the dependencies.**

   With [uv](https://docs.astral.sh/uv/) (recommended, uses `uv.lock`):

   ```bash
   git clone https://github.com/kuvondik/local-ai-chatbot.git
   cd local-ai-chatbot
   uv sync
   ```

   Or with pip:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

   `scripts/setup_env.sh` runs the pip steps and also creates `.env`.

3. **Create your `.env` file** (skip this if you ran `setup_env.sh`):

   ```bash
   cp .env.example .env
   ```

4. **Run the app:**

   ```bash
   uv run streamlit run src/ai_chatbot.py
   # or, inside the activated virtual environment:
   streamlit run src/ai_chatbot.py
   ```

   Then open http://localhost:8501.

In VS Code you can also start it from **Run and Debug → "Streamlit: ai_chatbot.py"**.

## Configuration

The app reads its settings from `.env` in the project root. Real environment
variables override values in `.env`. All settings are required unless marked
optional, and the app will not start if one is missing.

| Variable | Example | Description |
| --- | --- | --- |
| `CHATBOT_OLLAMA_URL` | `http://localhost:11434` | *Optional.* Ollama server address. Defaults to `$OLLAMA_HOST`, then `http://localhost:11434`. A bare `host` or `host:port` works too. |
| `CHATBOT_OLLAMA_TIMEOUT_SECONDS` | `2` | Seconds to wait when listing models. |
| `CHATBOT_MODELS_CACHE_TTL_SECONDS` | `30` | Seconds to cache the model list before asking Ollama again. |
| `CHATBOT_REASONING` | `false` | Let models that support "thinking" reason before answering (slower). |
| `CHATBOT_DEFAULT_MODEL` | `gemma4:e4b-mlx` | Model selected on start, if it is installed. |
| `CHATBOT_DEFAULT_SYSTEM_PROMPT` | `"You are a helpful…"` | System prompt for new sessions. |
| `CHATBOT_DEFAULT_TEMPERATURE` | `0.7` | 0.0 to 1.0. Lower is more focused, higher is more creative. |
| `CHATBOT_DEFAULT_NUM_CTX` | `4096` | Context size in tokens, 512 to 8192. |
| `CHATBOT_MAX_HISTORY_MESSAGES` | `20` | How many recent messages (user + assistant) are sent to the model. |
| `CHATBOT_CHATS_DIR` | `chats` | *Optional.* Where chats are saved. Relative paths are inside `outputs/`. Defaults to `outputs/chats`. |
| `CHATBOT_APP_TITLE` | `"AI Chatbot"` | Page and header title. |
| `CHATBOT_APP_ICON` | `💬` | Page and header icon. |

The theme (colors, font) is set in `.streamlit/config.toml`.

## Troubleshooting

- **The model list only shows the default model.** The app could not reach
  Ollama. Check that it is running (`ollama serve`) and that
  `CHATBOT_OLLAMA_URL` or `OLLAMA_HOST` points to it.
- **"validation error for Settings … Field required" on start.** A setting is
  missing from `.env`. The error names the field, for example
  `default_model`; add it as `CHATBOT_DEFAULT_MODEL`. Compare with
  `.env.example`.
- **An error appears instead of a reply.** The selected model may not be
  installed, or may be too large for your machine. Pull it with
  `ollama pull <model>` or choose another.
