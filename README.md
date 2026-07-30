# MLOps Experiment: DVC + MLflow + Git

This project demonstrates a complete MLOps workflow using:
- Python 3.10+
- Git for code versioning
- DVC for data versioning
- MLflow for experiment tracking
- scikit-learn, pandas, numpy, joblib

## Project structure

```text
MLops exp1/
├── create_dataset.py
├── dvc.yaml
├── requirements.txt
├── .gitignore
├── data/
│   └── iris.csv
├── models/
│   └── model.pkl
├── src/
│   └── train.py
└── README.md
```

## Step 1: Create and activate virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows PowerShell
```

## Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

## Step 3: Create dataset

```bash
python create_dataset.py
```

## Step 4: Initialize Git and DVC

```bash
git init
dvc init
dvc add data/iris.csv
git add .
git commit -m "Initial commit"
```

## Step 5: Train model and track MLflow experiments

```bash
python src/train.py --n-estimators 10
python src/train.py --n-estimators 50
python src/train.py --n-estimators 100
python src/train.py --n-estimators 200
```

## Step 6: Launch MLflow UI

```bash
mlflow ui
```

Then open: http://127.0.0.1:5000

## Step 7: Reproduce the pipeline

```bash
dvc repro
```

## Step 8: Push to GitHub

```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```
