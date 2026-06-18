# 1. Use a slim Python 3.11 base image
FROM python:3.11-slim

# 2. Set the working directory
WORKDIR /app

# 3. Install system-level build tools (needed for TensorFlow/C++)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy the dependency file and install
COPY pyproject.toml .
RUN pip install --no-cache-dir .

# 5. Copy the source code and model folders
COPY ./src /app/src
COPY ./models /app/models

# 6. Expose the port FastAPI runs on
EXPOSE 8000

# 7. Start the application
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]