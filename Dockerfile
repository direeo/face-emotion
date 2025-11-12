# Use Python 3.11 base image (TensorFlow compatible)
FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Copy and install dependencies
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel
RUN pip install -r requirements.txt

# Copy the rest of your code
COPY . .

# Expose the port Flask will run on
EXPOSE 10000

# Start your Flask app
CMD ["python", "app.py"]
