
# 1. Use Python 3.10 as the base image
FROM python:3.10-slim

# 2. Configure Python environment
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# 3. Set the working directory
WORKDIR /app

# 4. Copy dependency requirements
COPY requirements.txt .

# 5. Upgrade pip
RUN python -m pip install --upgrade pip

# 6. Install CPU versions of PyTorch and Torchvision
RUN pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# 7. Install remaining dependencies
RUN pip install -r requirements.txt

# 8. Copy application and trained model
COPY main.py .
COPY train.py .
COPY model.pt .

# 9. Expose FastAPI port
EXPOSE 8000

# 10. Start the FastAPI application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
