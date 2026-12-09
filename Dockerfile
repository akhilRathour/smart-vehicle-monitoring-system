# One image for the API and the dashboard. The GPU pipeline runs outside Docker.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements-web.txt .
RUN pip install -r requirements-web.txt
COPY alembic.ini ./
COPY alembic alembic
COPY api api
COPY dashboard dashboard
COPY db db
COPY pipeline/__init__.py pipeline/config.py pipeline/visits.py pipeline/
COPY ocr/__init__.py ocr/plate_format.py ocr/
RUN useradd --create-home app
USER app
EXPOSE 8000 8501
