FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Embed the pre-downloaded weights and your code directly
COPY local_indobert/ ./local_indobert/
COPY app.py .

CMD ["python", "app.py"]

