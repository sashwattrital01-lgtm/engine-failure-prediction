FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY . .
EXPOSE 8501
CMD [".venv/bin/streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true"]
