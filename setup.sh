#!/bin/bash

# Setup script for the Candidate-JD Matching System

echo "========================================="
echo "  Candidate-JD Matching System Setup"
echo "========================================="
echo ""

# Create virtual environment
echo "1. Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
echo ""
echo "2. Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "3. Installing dependencies..."
pip install -r requirements.txt

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    echo ""
    echo "4. Creating .env file..."
    cp .env.example .env
    echo "   Edit .env to add API keys (optional)"
else
    echo ""
    echo "4. .env file already exists"
fi

# Create necessary directories
echo ""
echo "5. Creating data and model directories..."
mkdir -p data models

echo ""
echo "========================================="
echo "  Setup Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "  1. Activate the virtual environment: source venv/bin/activate"
echo "  2. Start the API server: python run_server.py"
echo "  3. In another terminal, run the example: python examples/example_usage.py"
echo "  4. Visit http://localhost:8000/docs for interactive API documentation"
echo ""
