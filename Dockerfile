FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ./app /app
# En producción, esto apuntaría a s3://tu-bucket/
ENV BUCKET_PATH="/app/storage"
CMD ["python", "-c", "from model_loader import download_model; download_model(); import uvicorn; uvicorn.run('main:app', host='0.0.0.0', port=8000)"]