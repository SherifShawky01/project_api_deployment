# Hand Gesture Recognition API

A machine learning model that recognises 18 hand gestures, served as a REST API and used to steer a maze
game from the webcam. The best model, a support vector machine, reaches **97% accuracy** on held-out data.

https://github.com/user-attachments/assets/668f40ae-f375-4405-b5bc-702a2b4eae0e

## How it works

1. The browser reads the webcam and finds 21 hand points with MediaPipe.
2. It sends the x and y position of each point to `POST /predict`.
3. The API returns the gesture and a confidence score for every class.
4. The web page turns the gesture into an arrow key, and the player moves.

The web page is a fork of the course's maze game and lives in its own repository:
[MLOPs-final-forked-frontend](https://github.com/SherifShawky01/MLOPs-final-forked-frontend).

## Results

Five classifiers were trained on 25,675 hand samples, with 10% held back for testing. Every run was logged with MLflow.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **SVM** | **0.97** | **0.97** | **0.97** | **0.97** |
| XGBoost | 0.89 | 0.89 | 0.89 | 0.89 |
| Random Forest | 0.85 | 0.85 | 0.85 | 0.85 |
| Decision Tree | 0.72 | 0.72 | 0.72 | 0.72 |
| Logistic Regression | 0.66 | 0.66 | 0.66 | 0.64 |

![Confusion matrix of the SVM model](Results/labeled/confusion_matrix_SVM.png)

More detail: [model report](docs/model-report.md).

## Run it

```bash
git clone https://github.com/SherifShawky01/project_api_deployment.git
cd project_api_deployment
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Open `http://localhost:8000/docs` to try the API, or run `python sample_prediction.py` for one prediction
from the command line.

With Docker, this starts the API with Prometheus and Grafana:

```bash
docker compose up --build app prometheus grafana
```

| Address | What it shows |
|---|---|
| `localhost:8000/docs` | The API |
| `localhost:9090` | Prometheus |
| `localhost:3000` | Grafana dashboard |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/predict` | 42 numbers, `x1`, `y1` to `x21`, `y21`; returns the gesture and scores |
| GET | `/metrics` | Request counts and response times for Prometheus |

## Tests and delivery

```bash
python -m pytest tests
```

The tests cover the health check, a real prediction, a wrong data type, missing values and the metrics page.
On every push, [GitHub Actions](.github/workflows/docker-image.yml) runs the tests, builds the Docker image
and publishes it to Docker Hub. Deployment to Railway is included and switched on with one setting.

## What is in the repository

| Path | Contents |
|---|---|
| `main.py` | The API |
| `TrainAndLog.py` | Training and MLflow logging for all five models |
| `models/`, `Results/` | Trained models, scores and confusion matrices |
| `monitoring/` | Prometheus and Grafana setup |
| `docs/` | Model report and monitoring plan |
| `api/`, `app/`, `training/`, `mlflow/` | Service templates from the course, not used by the gesture API |

The monitoring setup and the service templates started from [dpleus/mlops](https://github.com/dpleus/mlops).
Built as the final project of the MLOps course at the Information Technology Institute (ITI).
