#!/bin/bash
set -e
mkdir -p ~/CS230_Project/logs
python3 -m venv ~/cs230-env
source ~/cs230-env/bin/activate
pip install --upgrade pip
pip install -r ~/CS230_Project/requirements.txt
pip install "tensorflow[and-cuda]"
python -m pytest -q ~/CS230_Project/tests
echo "Environment ready."
