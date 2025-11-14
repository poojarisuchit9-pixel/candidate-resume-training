#!/bin/bash

# Script to run the example usage
echo "========================================="
echo "  Running Example Usage"
echo "========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Virtual environment not found. Creating one..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install requirements if needed
if ! python -c "import fastapi" 2>/dev/null; then
    echo "Installing requirements..."
    pip install -r requirements.txt
fi

# Run the example
python examples/example_usage.py

deactivate
