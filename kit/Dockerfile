FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY . /app/kit
# The frozen engine is uploaded separately (kit never copies or edits it):
#   /app/engine/analyze_locked.py  must hash to host_config.engine_sha256
ENV KIT_ROOT=/data KIT_ENGINE=/app/engine/analyze_locked.py PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8080
CMD ["python", "/app/kit/serve_results.py", "--root", "/data", "--port", "8080"]
