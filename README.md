# Local AI Chatbot

A private chat app for models running on your own machine. It is built with
[Streamlit](https://streamlit.io) and [LangChain](https://www.langchain.com),
and talks to a local [Ollama](https://ollama.com) server. Nothing leaves your
computer.

## Features

- Streams replies as they are generated
- Pick any model installed in Ollama
- Settings dialog for temperature, context size and system prompt
- Chat history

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
