# AI Engineering | Model Deployment & Experiment Tracking

> From notebook-based machine learning to reusable Python scripts, tracked experiments and HTTP inference APIs.

**Academic project — KeepCoding Full Stack AI program, Model Deployment module.**

## Project scope

This repository connects model development with practical software engineering through two complementary exercises: a text classification workflow with MLflow and a FastAPI service exposing pretrained language-model pipelines.

## Technical implementation

### Experiment tracking

- A subset of the 20 Newsgroups dataset.
- NLTK-based text cleaning and TF-IDF vectorization.
- Logistic regression training and evaluation with scikit-learn.
- MLflow tracking of model parameters and metrics, including accuracy, precision, recall and F1-score.
- Reusable functions and a command-line entry point for configurable training.

### Model serving

- FastAPI application exposing seven GET endpoints in the original exercise.
- Hugging Face Transformers pipelines for tasks including summarization, text generation, sentiment analysis and translation.
- Interactive OpenAPI documentation and local serving with Uvicorn.
- Experimental remote access through ngrok.

## Repository structure

| File | Purpose |
| --- | --- |
| [Experiment notebook](Practica-despliegue-algoritmos.ipynb) | Training, MLflow and API demonstrations |
| [funciones.py](funciones.py) | Reusable data and training functions |
| [main.py](main.py) | Command-line training entry point |
| [practica_fastapi.py](practica_fastapi.py) | Inference API |

## Run locally

Install the libraries imported by the scripts, including scikit-learn, NLTK, MLflow, FastAPI, Uvicorn and Transformers. Review the notebook for setup details.

```bash
python main.py --help
mlflow ui
uvicorn practica_fastapi:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs to inspect the available API operations.

## Engineering takeaways

The project demonstrates modular Python, experiment tracking, model serving and API integration. It is a local educational prototype: authentication, request validation, model lifecycle management, automated testing and monitoring would be required before a production deployment.
