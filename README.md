# Local AI Chatbot

A private chat app for models running on your own machine. It is built with
[Streamlit](https://streamlit.io) and [LangChain](https://www.langchain.com),
and talks to a local [Ollama](https://ollama.com) server. Nothing leaves your
computer.

## Features

- Streams replies as they are generated
- Pick any model installed in Ollama
- Settings dialog for temperature, context size and system prompt
- Chat history in the sidebar: open, rename and delete past chats

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/download), running locally or on a machine you can reach
- At least one model pulled in Ollama

## Getting started

1. **Install Ollama and pull a model.** Use the model you set as
   `CHATBOT_DEFAULT_MODEL`, or any other:

   ```bash
   ollama pull gemma4:e4b-mlx
   ```

2. **Clone the repository and set it up:**

   ```bash
   git clone https://github.com/kuvondik/local-ai-chatbot.git
   cd local-ai-chatbot
   uv sync
   cp .env.example .env
   ```

   `scripts/setup_env.sh` does the same: it runs `uv sync` and creates `.env`
   if there isn't one.

3. **Run the app:**

   ```bash
   uv run streamlit run app.py
   ```

   Then open http://localhost:8501.

In VS Code you can also start it from **Run and Debug → "Streamlit: ai_chatbot"**,
which runs the app under the debugger so breakpoints work.

## Configuration

Settings are read from `.env` in the project root (variables in the
environment take precedence). Every variable starts with `CHATBOT_`; see
[`.env.example`](.env.example) for the full list with comments.

| Variable | Purpose |
| --- | --- |
| `CHATBOT_OLLAMA_URL` | Ollama server. Optional: defaults to `$OLLAMA_HOST`, then `http://localhost:11434` |
| `CHATBOT_DEFAULT_MODEL` | Model selected when the app starts |
| `CHATBOT_DEFAULT_SYSTEM_PROMPT`, `CHATBOT_DEFAULT_TEMPERATURE`, `CHATBOT_DEFAULT_NUM_CTX` | Defaults for the Settings dialog |
| `CHATBOT_REASONING` | Let models that support it think before answering |
| `CHATBOT_MAX_HISTORY_MESSAGES` | How many recent messages are sent to the model |
| `CHATBOT_CHATS_DIR` | Where chats are saved. Optional, see below |
| `CHATBOT_APP_TITLE`, `CHATBOT_APP_ICON` | Page title and icon |

The app's theme is in [`.streamlit/config.toml`](.streamlit/config.toml).

## Chat history

Each chat is saved as a JSON file in `outputs/chats/` inside the project
folder. Set `CHATBOT_CHATS_DIR` to use another folder: an absolute path is used
as is, a relative one is placed inside `outputs/`. The `outputs/` folder is
ignored by git.

## Development

[Ruff](https://docs.astral.sh/ruff/) and [pytest](https://docs.pytest.org) are
installed by `uv sync` as dev dependencies.

```bash
uv run ruff check .   # lint
uv run pytest         # run the tests
```

The tests don't need Ollama or a `.env` file: they replace Ollama with a fake
and save chats to a temporary folder.

## License

[MIT](LICENSE)
