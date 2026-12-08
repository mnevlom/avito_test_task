FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
COPY src ./src
RUN python -m pip install --no-cache-dir '.[test]'
COPY tests ./tests
CMD ["python", "-m", "pytest", "-q"]
