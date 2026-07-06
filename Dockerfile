FROM python:3.14-slim

WORKDIR /workspace

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY scripts ./scripts
COPY data ./data

RUN pip install --no-cache-dir -e .[app,ml]

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]

