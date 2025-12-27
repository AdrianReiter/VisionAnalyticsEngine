# Use a lightweight Python base image
FROM python:3.9-slim

# Set environment variables to prevent Python from writing pyc files and buffering stdout
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies required for OpenCV and other libs
# libgl1-mesa-glx and libglib2.0-0 are often needed even for headless opencv
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
# Copy model if present (or download it in the code/entrypoint)
# For this example, we assume the model might be downloaded at runtime or copied if exists
# COPY *.pt .

# Run the pipeline
CMD ["python", "src/main.py"]
