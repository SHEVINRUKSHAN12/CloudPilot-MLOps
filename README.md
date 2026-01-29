# ☁️ CloudPilot-MLOps

> A Cloud-Native Machine Learning Operations (MLOps) Platform for Customer Churn Prediction using FastAPI, MLflow, Docker, Kubernetes, and GitHub Actions.

---

# 📌 Overview

CloudPilot-MLOps is a learning/demo project for customer churn prediction. It includes a trained scikit-learn model, a FastAPI prediction service, a React dashboard, model-training scripts, and example Docker/Kubernetes/MLflow integrations.

It demonstrates parts of an ML application's lifecycle, but it is **not a production-ready customer-data service**. The API currently has no authentication or authorization, the model has not been validated on current real-world customer data, and the cloud/Kubernetes setup has not been verified as a secured production deployment. See [Implementation Status & Production Readiness](#implementation-status--production-readiness) before deploying it.

---

# ✨ Key Features

- 📊 Customer Churn Prediction
- 🤖 Multiple Machine Learning Algorithms
- 🏆 Automatic Best Model Selection
- 📈 MLflow Experiment Tracking
- ⚡ FastAPI REST API
- 📚 Interactive Swagger Documentation
- 🐳 Docker Containerization
- ☸️ Kubernetes Deployment
- 🔄 GitHub Actions CI
- 🔐 Environment Configuration
- 🧩 Modular Project Architecture
- 🧪 Local demo; deployment manifests are examples, not a production deployment

---

# 📂 Project Structure

```text
CloudPilot-MLOps
│
├── .github/
│   └── workflows/
│       └── python-ci.yml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── images/
│
├── k8s/
│   ├── namespace.yaml
│   ├── deployment.yaml
│   ├── service.yaml
│   └── hpa.yaml
│
├── models/
│
├── reports/
│   └── metrics/
│
├── src/
│   ├── api/
│   ├── config/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── schemas/
│   ├── services/
│   └── tracking/
│
├── Dockerfile
├── .dockerignore
├── .env.example
├── requirements.txt
└── README.md
```

---

# 🛠️ Technology Stack

| Category | Technologies |
|-----------|--------------|
| Programming Language | Python 3.12 |
| Machine Learning | Scikit-Learn, XGBoost |
| Data Processing | Pandas, NumPy |
| API Framework | FastAPI |
| Experiment Tracking | MLflow |
| Containerization | Docker |
| Container Orchestration | Kubernetes |
| CI | GitHub Actions |
| Documentation | Swagger UI |
| Version Control | Git & GitHub |

---

# 🤖 Machine Learning Pipeline

The project follows a complete end-to-end Machine Learning workflow.

## 📌 Data Processing

- Data inspection
- Missing value handling
- Feature engineering
- Feature encoding
- Train/Test split
- Pipeline creation

---

## 📌 Models Trained

| Model | Status |
|--------|---------|
| Logistic Regression | ✅ |
| Decision Tree | ✅ |
| Random Forest | ⭐ Best Model |
| Support Vector Machine | ✅ |
| XGBoost | ✅ |

---

# 🏆 Best Model

**Random Forest Classifier**

Selection Criteria

- Highest F1 Score
- Balanced Precision & Recall
- Stable ROC-AUC

Generated Files

```
models/best_model.joblib

models/best_model_metadata.json
```

---

# 📊 Model Performance

| Metric | Score |
|----------|-------|
| Accuracy | 0.7555 |
| Precision | 0.5284 |
| Recall | 0.7460 |
| F1 Score | 0.6186 |
| ROC-AUC | 0.8262 |

Performance comparison is automatically exported to

```
reports/metrics/model_comparison.csv
```
# 📈 MLflow Experiment Tracking

CloudPilot-MLOps uses **MLflow** to track every machine learning experiment.

Each experiment automatically records:

- Experiment Name
- Model Parameters
- Training Metrics
- Training Duration
- Model Artifacts
- Best Model
- Performance Comparison

### Launch MLflow

```bash
mlflow ui
```

Open:

```text
http://127.0.0.1:5000
```

---

## 📷 MLflow Dashboard

<p align="center">
<img src="docs/images/mlflow-dashboard.png" width="900">
</p>

---

# 🌐 FastAPI REST API

The trained machine learning model is deployed using **FastAPI**.

### Available Endpoints

| Method | Endpoint | Description |
|---------|----------|-------------|
| GET | `/` | Home |
| GET | `/health` | Health Check |
| POST | `/predict` | Customer Churn Prediction |

---

## Swagger Documentation

Open

```text
http://localhost:8000/docs
```

---

## 📷 Swagger Documentation

<p align="center">
<img src="docs/images/swagger-ui.png" width="900">
</p>

---

# 📡 Prediction API Example

## Request

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 79.85,
  "TotalCharges": 958.20
}
```

---

## Response

```json
{
  "prediction": "Yes",
  "probability": 0.7613,
  "model_name": "Random Forest"
}
```

---

## 📷 Prediction Response

<p align="center">
<img src="docs/images/prediction-api.png" width="900">
</p>

---

# 🔐 Environment Configuration

CloudPilot-MLOps uses environment variables for configuration.

Copy the example configuration.

## Windows PowerShell

```powershell
Copy-Item .env.example .env
```

## Linux / macOS

```bash
cp .env.example .env
```

---

### Configurable Settings

- API_HOST
- API_PORT
- MODEL_PATH
- MLFLOW_TRACKING_URI
- MLFLOW_EXPERIMENT_NAME
- APP_ENV
- LOG_LEVEL

---

# 🚀 Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/SHEVINRUKSHAN12/CloudPilot-MLOps.git

cd CloudPilot-MLOps
```

---

## 2️⃣ Create Virtual Environment

### Windows

```powershell
python -m venv venv

venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️⃣ Configure Environment

Windows

```powershell
Copy-Item .env.example .env
```

Linux

```bash
cp .env.example .env
```

---

## 5️⃣ Prepare the training data

```bash
python src/features/preprocess.py
```

This creates train/test CSV files under `data/processed/`.

## 6️⃣ Start MLflow

In a separate terminal, from the project root:

```bash
mlflow ui
```

Open `http://127.0.0.1:5000`. Keep this process running while training so experiment runs can be recorded.

## 7️⃣ Train and compare models

```bash
python src/models/compare_models.py
```

Training compares several models, selects the best F1-score model, saves it under `models/`, logs experiment runs to MLflow, and writes `reports/metrics/model_comparison.csv`.

---

## 8️⃣ Start FastAPI

```bash
uvicorn src.api.app:app --reload
```

Swagger UI is at `http://localhost:8000/docs`.

## 9️⃣ Start the Dashboard (optional)

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`.

## 🔟 Run the automated tests

```bash
python -m pytest -q
```

---

# ⚠️ Implementation Status & Production Readiness

| Area | Current status |
|---|---|
| Dashboard + prediction API | Implemented and locally testable with the included model |
| Dependency consistency | Exact versions are pinned in `requirements.txt`; use the project virtual environment |
| Automated checks | CI runs Python API/model tests and builds the frontend |
| Training + model comparison | Scripts are present; training needs the preprocessing step and local MLflow tracking service |
| MLflow | Tracking code is present; the MLflow server is a separate process and is not automatically started |
| Docker | A Dockerfile is present; build/run is an example and needs validation for your target environment |
| Kubernetes | Example manifests are present; local manifests are not a managed-cloud production deployment; HPA needs a metrics server |
| Production security | Not implemented: no user authentication/authorization, TLS termination, rate limiting, audit policy, or privacy controls |
| Model operations | No automatic retraining, drift monitoring, approval workflow, or model registry promotion |

**Do not submit real customer or personal data to the demo.** Before real use, add an authenticated access layer, HTTPS, secrets management, data minimization/retention rules, access auditing, and an organizational privacy review. Validate model quality and fairness on representative current data, monitor it, and keep a human responsible for retention decisions. A churn probability is an estimate, not a certainty.

`requirements.txt` pins scikit-learn to 1.9.0. Model training records the Python and scikit-learn versions in `models/best_model_metadata.json`; the checked-in model was retrained with the pinned environment. Install and run the API in the project's virtual environment to avoid loading that artifact with a different global Python/scikit-learn installation.

---

# 🐳 Docker

## Build Docker Image

```bash
docker build -t cloudpilot-mlops .
```

---

## Run Container

```bash
docker run -d --name cloudpilot-api -p 8000:8000 cloudpilot-mlops
```

---

## Verify Running Container

```bash
docker ps
```

---

## Stop Container

```bash
docker stop cloudpilot-api
```

---

## 📷 Docker Container

<p align="center">
<img src="docs/images/docker-running.png" width="900">
</p>

---
# ☸️ Kubernetes Deployment

CloudPilot-MLOps can also be deployed using **Docker Desktop Kubernetes**.

### Kubernetes Resources

- Namespace
- Deployment
- Service
- Horizontal Pod Autoscaler (HPA)
- Two FastAPI Replicas

---

## Step 1: Build the Docker Image

Before deploying to Kubernetes, build the Docker image locally.

```bash
docker build -t cloudpilot-mlops:v2 .
```

---

## Step 2: Deploy to Kubernetes

```bash
kubectl apply -f k8s/
```

---

## Step 3: Verify Deployment

```bash
kubectl get all -n cloudpilot
```

---

## Step 4: Access the API

```bash
kubectl port-forward service/cloudpilot-service 8000:80 -n cloudpilot
```

Open your browser:

```text
http://localhost:8000/docs
```

---

## 📷 Kubernetes Pods

<p align="center">
<img src="docs/images/kubernetes-pods.png" width="900">
</p>

---

## 📷 Kubernetes Resources

<p align="center">
<img src="docs/images/kubernetes-resources.png" width="900">
</p>

---

## 📷 Kubernetes Prediction

<p align="center">
<img src="docs/images/kubernetes-prediction.png" width="900">
</p>

---

# 🔄 GitHub Actions Continuous Integration

CloudPilot-MLOps includes an automated **Continuous Integration (CI)** pipeline using GitHub Actions.

Every push or pull request to the **main** branch automatically:

- ✅ Installs project dependencies
- ✅ Verifies Python source files
- ✅ Performs Python syntax checks
- ✅ Runs API/model tests
- ✅ Builds the React frontend

Workflow file:

```text
.github/workflows/python-ci.yml
```

---

# 📌 Repository Highlights

✔ End-to-End Machine Learning Pipeline

✔ Multiple Machine Learning Models

✔ Automatic Best Model Selection

✔ MLflow Experiment Tracking

✔ FastAPI REST API

✔ Docker Containerization

✔ Kubernetes Deployment

✔ GitHub Actions CI (tests and frontend build)

✔ Modular Software Architecture

✔ Example Docker and Kubernetes deployment configuration

✔ Environment Configuration

✔ Interactive Swagger Documentation

---

# 🔮 Future Improvements

The following enhancements are planned for future releases:

- ☁️ Azure Cloud Deployment
- 📈 Prometheus Monitoring
- 📊 Grafana Dashboards
- 🤖 MLflow Model Registry
- 🔄 Automatic Model Retraining
- 🚀 Complete CI/CD Deployment Pipeline
- 🧠 LLMOps Integration
- 📦 Helm Chart Support
- 📉 Data Drift Detection
- 📊 Model Performance Monitoring
- 🔔 Alerting & Logging
- 🌍 Multi-Cloud Deployment Support

---

# 📄 License

This project is licensed under the **MIT License**.

See the **LICENSE** file for more information.

---

# ⭐ Support

If you found this project useful,

please consider giving it a ⭐ on GitHub.

Your support motivates future improvements and open-source development.

---

<p align="center">

## 🚀 Built with Python, FastAPI, Docker, Kubernetes & MLflow

</p>
