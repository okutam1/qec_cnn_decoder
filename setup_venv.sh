#!/bin/bash
# Creates a virtual environment in this project folder and installs everything the project needs.
# Run from anywhere:  bash setup_venv.sh
set -e
cd "$(dirname "$0")"

echo "Creating virtual environment in .venv ..."
python3 -m venv .venv

echo "Installing packages (this can take a few minutes; torch is large) ..."
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo
echo "Checking the installation ..."
.venv/bin/python -c "import stim, pymatching, numpy, matplotlib, torch; print('stim', stim.__version__, '| pymatching', pymatching.__version__, '| numpy', numpy.__version__, '| torch', torch.__version__)"
.venv/bin/python model.py

echo
echo "Done. Activate the environment with:  source .venv/bin/activate"
