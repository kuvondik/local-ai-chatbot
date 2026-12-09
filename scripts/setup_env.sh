python -m venv .venv
source ./.venv/bin/activate
pip install -e .
# The app reads its settings from .env; start from the example if there is none.
[ -f .env ] || cp .env.example .env
