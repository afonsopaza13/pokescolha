# PokEscolha — imagem de inferência (API + interface web)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    POKESCOLHA_THREADS=2

WORKDIR /app

# 1) dependências (camada reaproveitada enquanto requirements não mudam)
COPY requirements-api.txt .
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-api.txt

# 2) código, interface, pesos treinados e métricas registradas
COPY params.yaml pyproject.toml ./
COPY src ./src
COPY web ./web
COPY models/best.pt models/tokenizer.json ./models/
COPY reports/metrics ./reports/metrics

# 3) não rodar como root
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["uvicorn", "pokescolha.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
