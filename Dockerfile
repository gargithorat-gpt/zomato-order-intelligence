FROM python:3.12-slim

WORKDIR /app

# Dependencies first so this layer is cached when only the code changes.
# The CPU-only PyTorch index keeps the image small (the default PyPI torch pulls in CUDA libraries).
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
# Current XGBoost Linux wheels bundle OpenMP. Only if `import xgboost` fails in the image, add:
# RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY models/ models/
COPY data/restaurants.csv data/help_center.json data/

# The Chroma store is gitignored and absent from the build context. Without network access for the model
# downloads, /support/ask either answers with the offline TF-IDF stand-in or returns the refusal string.
ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
