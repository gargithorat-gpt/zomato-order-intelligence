Docker is not installed on my machine, so the image was not built; the Dockerfile is committed and the same API runs locally with: PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
