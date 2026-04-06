# 1. Base GPU image
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

# 2. Avoid prompts
ENV DEBIAN_FRONTEND=noninteractive

# 3. Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    ffmpeg \
    git \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# 4. Set working directory
WORKDIR /app

# 5. Copy dependencies
COPY requirements.txt .

# 6. Install Python packages
RUN pip3 install --no-cache-dir -r requirements.txt

# 7. Copy code
COPY . .

# 8. Expose port
EXPOSE 8000

# 9. Start app
CMD ["python3", "app/main.py"]