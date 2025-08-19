# Dockerfile
FROM python:3.11-slim

# Set the environment variable to tell the library where to cache
ENV SENTENCE_TRANSFORMERS_HOME=/app/cache

# Explicitly create the cache directory and grant write permissions
RUN mkdir -p /app/cache && \
    chmod -R 777 /app/cache

# Set the working directory
WORKDIR /app

# Copy requirements and install dependencies first
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the caching script and run it to download the model
COPY cache_model.py .
RUN python cache_model.py

# Copy the rest of your application code
COPY . .

# Command to run your FastAPI server on the correct port for Hugging Face
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]