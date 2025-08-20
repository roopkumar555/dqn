# Dockerfile

# Use an official lightweight Python runtime as a parent image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt requirements.txt

# Install any needed packages specified in requirements.txt
# --no-cache-dir reduces image size, --trusted-host is for potential network issues
RUN pip install --no-cache-dir --trusted-host pypi.python.org -r requirements.txt

# Copy the rest of your application's code from your local machine to the container at /app
COPY . .

# Command to run your application
CMD ["python", "main.py"]