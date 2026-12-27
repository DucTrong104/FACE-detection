FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements-central.txt .
RUN pip install --no-cache-dir -r requirements-central.txt
COPY central ./central
RUN useradd --no-create-home --uid 10001 central
USER central
EXPOSE 8000
# Chỉ Caddy trong mạng nội bộ của compose gọi tới cổng này
CMD ["uvicorn", "central.api:app", "--host", "0.0.0.0", "--port", "8000"]
