# Choose an appropriate base image
FROM python:3.10-slim

WORKDIR /app

# Copy necessary files and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY model.pt .

EXPOSE 8000

# Set up the command to run your FastAPI application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]