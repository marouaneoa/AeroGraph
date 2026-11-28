FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY aerograph ./aerograph
COPY ontology ./ontology
COPY data/samples ./data/samples
COPY data/benchmark ./data/benchmark
RUN pip install --no-cache-dir .
EXPOSE 8000

CMD ["uvicorn", "aerograph.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
