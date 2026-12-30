FROM python:3.11-slim
WORKDIR /app
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY app.py .
COPY src ./src
COPY templates ./templates
COPY static ./static
EXPOSE 8080
CMD ["python", "app.py"]
