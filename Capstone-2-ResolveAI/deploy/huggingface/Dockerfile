# ResolveAI on Hugging Face Spaces (free CPU Space, Docker SDK). One container: API (internal :8000) + Gradio desk (:7860).
# LLMs: Groq API. Embeddings: fastembed on CPU (no Ollama in the cloud).
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt requirements-ui.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ui.txt
COPY resolveai ./resolveai
COPY knowledge ./knowledge
COPY ui ./ui
COPY deploy/huggingface/start.sh ./start.sh
RUN mkdir -p /app/storage && chown -R user:user /app && chmod +x start.sh
USER user
ENV HOME=/home/user PYTHONUNBUFFERED=1 \
    RESOLVE_SMALL_PROVIDER=groq RESOLVE_SMALL_MODEL=openai/gpt-oss-20b \
    RESOLVE_STRONG_PROVIDER=groq RESOLVE_STRONG_MODEL=openai/gpt-oss-120b \
    RESOLVE_EMBED_PROVIDER=fastembed RESOLVE_API_URL=http://127.0.0.1:8000 \
    GRADIO_SERVER_NAME=0.0.0.0 GRADIO_ANALYTICS_ENABLED=False \
    CREWAI_TELEMETRY_OPT_OUT=true CREWAI_TRACING_ENABLED=false
EXPOSE 7860
CMD ["./start.sh"]
