FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
COPY src ./src
COPY configs ./configs
RUN python -m pip install --no-cache-dir '.[test]'
COPY tools ./tools
COPY tests ./tests
CMD ["python", "-m", "pytest", "-q"]
