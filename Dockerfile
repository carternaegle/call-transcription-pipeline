FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    curl \
    build-essential \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (latest openai-whisper for turbo support)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install \
      fastapi==0.104.1 \
      uvicorn==0.24.0 \
      openai-whisper \
      python-multipart==0.0.6 \
      requests==2.31.0 \
      librosa==0.10.1 \
      numpy==1.24.3 \
      scipy==1.11.4 \
      soundfile==0.12.1

# Copy application code
COPY app.py .

# Create necessary directories
RUN mkdir -p /app/logs /tmp

# Expose port
EXPOSE 5000

# Unbuffered stdout/stderr
ENV PYTHONUNBUFFERED=1

# Run the app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "5000", "--reload"]
