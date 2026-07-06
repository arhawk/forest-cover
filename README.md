# Forest Cover Demo

An interview-style demo built from the COMP5310 Forest Cover project.

It focuses on one strong story:

- predict forest cover type from terrain, soil, and wilderness features
- show a clickable UI for single-case prediction
- keep a CLI for fast, reproducible inference
- compare a lightweight baseline with an optional stronger ML backend

## What ships in this repo

- `app/streamlit_app.py` - interactive web UI
- `scripts/demo.py` - CLI demo
- `scripts/train.py` - model training and artifact export
- `scripts/evaluate.py` - train/test evaluation
- `src/forest_cover_demo/` - shared data, model, and pipeline code
- `data/clean/Clean_Forest_Cover.csv` - cleaned coursework dataset

## Setup

Create and activate a virtual environment:

```bash
cd forest-cover-demo
python3 -m venv .venv
source .venv/bin/activate
```

Install the demo dependencies:

```bash
pip install -e .[app,ml]
```

If you only want the CLI and the pure-Python fallback model:

```bash
pip install -e .
```

## Run

CLI demo:

```bash
forest-cover-demo
```

Single preset prediction:

```bash
forest-cover-demo --sample spruce
```

Web UI:

```bash
streamlit run app/streamlit_app.py
```

Train a model:

```bash
forest-cover-train --model auto
```

Evaluate:

```bash
forest-cover-evaluate --model auto
```

## Design notes

- The repository defaults to the cleaned Forest Cover dataset because it is the strongest analysis from the coursework.
- The shared pipeline prefers an ML backend when the optional dependencies are installed.
- If `xgboost` is not available, the repo falls back to a pure-Python centroid classifier so the demo still works.

## Demo story

The UI is designed for interview use:

- choose a preset or enter your own terrain values
- see the predicted cover type and top probabilities
- inspect the most influential features
- compare model performance against a baseline
