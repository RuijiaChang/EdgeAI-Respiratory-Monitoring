FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY backend /app/backend
COPY results /app/results
ENV PYTHONPATH=/app/backend
EXPOSE 8000
CMD ["python", "backend/scripts/run_backend.py"]
