FROM python:3.12-slim AS base

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

RUN pip install --no-cache-dir .

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD edge-inference health || exit 1

ENTRYPOINT ["edge-inference"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]
