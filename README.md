
# MNIST Classifier: Model Training, Experiment Tracking, and Deployment

Module 2 and Module 3 assignments for the MLOps course at Iowa State University.

This project implements an end-to-end machine learning pipeline for handwritten digit classification using PyTorch and the MNIST dataset.

Weights & Biases (W&B) is used for experiment tracking, performance monitoring, model versioning, and automated report generation.

The selected trained model is deployed using FastAPI and Docker. GitHub Actions automates testing, Docker image building, and publishing to GitHub Container Registry (GHCR). Continuous deployment is implemented on Jetstream2 using Cron, with health checks and rollback protection.

## Project Links

- [GitHub Repository](https://github.com/rvp-singh/mnist-mlops)
- [Weights & Biases Project](https://forge.coreweave.com/wandb/rvsingh5863-iowa-state-university/mnist-mlops)
- [Final W&B Report](https://forge.coreweave.com/wandb/rvsingh5863-iowa-state-university/mnist-mlops/reports/MNIST-Classifier---Training-&-Experiment-Tracking--VmlldzoxODQwOTUzNA==)
- [GitHub Actions CI/CD Pipeline](https://github.com/rvp-singh/mnist-mlops/actions)

## Project Overview

| File | Description |
|---|---|
| train.py | Model implementation, training, evaluation, and experiment tracking |
| model.pt | Trained weights of the selected model |
| requirements.txt | Python dependencies |
| make_report.py | Automated W&B report generation |
| sweep.yaml | Configuration for optional hyperparameter sweeps |
| main.py | FastAPI application and model inference |
| Dockerfile | Docker image configuration |
| .dockerignore | Excludes unnecessary files from Docker builds |
| .gitignore | Excludes local environments, datasets, and temporary files |
| tests/test_api.py | Automated API tests |
| .github/workflows/deploy.yml | GitHub Actions CI workflow |
| scripts/deploy.sh | Automated Jetstream2 deployment script |
| README.md | Project documentation and execution instructions |

## Project Structure

```text
mnist-mlops/
├── .github/
│   └── workflows/
│       └── deploy.yml
├── scripts/
│   └── deploy.sh
├── tests/
│   └── test_api.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── main.py
├── train.py
├── model.pt
├── make_report.py
├── requirements.txt
├── sweep.yaml
└── README.md
```

## Overall MLOps Pipeline

```text
MNIST Dataset
      |
Data Preprocessing
      |
PyTorch Model Training
      |
W&B Experiment Tracking
      |
Model Evaluation and Selection
      |
Trained Model (model.pt)
      |
FastAPI Model Deployment
      |
Automated API Testing
      |
Docker Containerization
      |
GitHub Actions CI
      |
GitHub Container Registry
      |
Jetstream2 Continuous Deployment
      |
Health Check and Prediction Service
```

---

# Module 2: Model Training and Experiment Tracking

## 1. Dataset

The MNIST dataset contains grayscale images of handwritten digits from 0 to 9.

- Training images: 60,000
- Validation images: 10,000 from the official MNIST test split
- Image dimensions: 28 x 28 pixels
- Input features: 784
- Output classes: 10
- Normalization mean: 0.1307
- Normalization standard deviation: 0.3081

The dataset is downloaded automatically during training.

## 2. Model Architecture

The LogisticRegression class supports both multinomial logistic regression and multilayer perceptron (MLP) architectures.

Each hidden layer consists of:

- Fully connected linear layer
- ReLU activation
- Dropout

The final linear layer produces 10 output logits.

Three model configurations were evaluated:

1. Default MLP with hidden layers [128, 64].
2. Logistic regression without hidden layers.
3. Larger MLP with hidden layers [256, 128].

All models were trained using the Adam optimizer, CrossEntropyLoss, and StepLR learning rate scheduler.

## 3. Training Environment

- Platform: Jetstream2
- Operating system: Ubuntu 22.04
- Python: 3.10
- Framework: PyTorch
- GPU: NVIDIA GRID A100X-20C
- GPU memory: 20 GB
- Experiment tracking: Weights & Biases
- Random seed: 42

## 4. Installation

Clone the repository:

```bash
git clone https://github.com/rvp-singh/mnist-mlops.git
cd mnist-mlops
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

For Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Authenticate with Weights & Biases for training and experiment tracking:

```bash
wandb login
```

W&B authentication is not required for running the deployed prediction API.

## 5. Model Training

### Experiment 1: Default MLP

```bash
python train.py --run-name default
```

### Experiment 2: Logistic Regression

```bash
python train.py --lr 0.01 --hidden-layers --run-name logreg-baseline
```

### Experiment 3: Larger MLP

```bash
python train.py --lr 0.001 --hidden-layers 256 128 --dropout 0.3 --batch-size 128 --run-name mlp-256-128
```

Each experiment runs for 10 epochs.

The training script automatically selects CUDA, Apple MPS, or CPU depending on hardware availability.

Each training run overwrites model.pt and best_model.pt. Save copies of these files between experiments if individual checkpoints are needed.

The repository already contains the selected trained model. Retraining is not required for deployment.

If retraining is performed with a different architecture, the model configuration in main.py must be updated accordingly.

## 6. Hyperparameter Comparison

| Parameter | Default MLP | Logistic Regression | Larger MLP |
|---|---:|---:|---:|
| Hidden layers | [128, 64] | None | [256, 128] |
| Learning rate | 0.01 | 0.01 | 0.001 |
| Batch size | 64 | 64 | 128 |
| Dropout | 0.2 | Not applied | 0.3 |
| Epochs | 10 | 10 | 10 |
| Trainable parameters | 109,386 | 7,850 | 235,146 |

## 7. Experimental Results

| Metric | Default MLP | Logistic Regression | Larger MLP |
|---|---:|---:|---:|
| Validation accuracy | 97.11% | 92.25% | **98.26%** |
| Validation loss | 0.1226 | 0.3113 | **0.0577** |
| Macro precision | 97.08% | 92.22% | **98.26%** |
| Macro recall | 97.09% | 92.13% | **98.23%** |
| Macro F1-score | 97.08% | 92.15% | **98.24%** |
| Training time (s) | 134.15 | 126.59 | **122.55** |

The larger MLP achieved the highest validation accuracy and lowest validation loss among the three tested configurations.

## 8. Experiment Tracking and Monitoring

The following information is recorded in Weights & Biases.

### Configuration

- Model architecture
- Learning rate
- Batch size
- Dropout rate
- Number of epochs
- Number of trainable parameters
- Training device
- Optimizer and scheduler settings

### Training Metrics

- Training loss
- Training accuracy
- Batch accuracy
- Gradient L2 norm
- Learning rate
- Gradient and parameter histograms

### Validation Metrics

- Validation accuracy
- Validation loss
- Macro precision
- Macro recall
- Macro F1-score
- Per-class precision and recall
- Confusion matrix

### Computational Metrics

- Training time per epoch
- Total training time

### Sample Predictions

Sample MNIST images are logged during each epoch, including predicted labels, actual labels, confidence scores, and prediction correctness.

### Model Versioning

Model weights are saved using:

```python
torch.save(model.state_dict(), "model.pt")
```

The final and best model checkpoints are also recorded as versions of the mnist-classifier W&B model artifact.

## 9. Automated W&B Report

The automated report includes 17 graphs covering:

- Training performance
- Validation performance
- Computational performance
- Hyperparameter comparison
- Parallel coordinates visualization

Sample prediction images, experimental results, conclusions, and limitations are also included.

To reproduce the hyperparameter visualizations, copy the configuration values into the run summaries:

```python
import wandb

api = wandb.Api()

runs = api.runs(
    "rvsingh5863-iowa-state-university/mnist-mlops"
)

for run in runs:
    if run.id not in ["jj0wue7z", "nwpzb5ph", "63phi44l"]:
        continue

    for key in [
        "learning_rate",
        "batch_size",
        "dropout_rate",
        "num_parameters"
    ]:
        run.summary[f"hp_{key}"] = run.config[key]

    run.summary.update()
```

These additional summary fields are copied from the original configurations after training for visualization purposes.

Generate the report:

```bash
python make_report.py --entity rvsingh5863-iowa-state-university --project mnist-mlops
```

### Final Report

[MNIST Classifier - Training and Experiment Tracking](https://forge.coreweave.com/wandb/rvsingh5863-iowa-state-university/mnist-mlops/reports/MNIST-Classifier---Training-&-Experiment-Tracking--VmlldzoxODQwOTUzNA==)

## 10. Optional Hyperparameter Sweep

A sweep configuration is provided for additional experiments.

```bash
wandb sweep sweep.yaml
wandb agent <entity>/mnist-mlops/<sweep-id> --count 8
```

Replace the entity and sweep ID placeholders with the actual values.

The three reported experiments were performed manually using different model configurations.

## 11. Selected Model for Deployment

The larger MLP was selected for deployment in Module 3 because it achieved the highest validation accuracy and lowest validation loss among the three tested configurations.

Selected model configuration:

| Parameter | Value |
|---|---|
| Input dimension | 784 |
| Hidden layers | [256, 128] |
| Output dimension | 10 |
| Dropout rate | 0.3 |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 10 |
| Validation accuracy | 98.26% |
| Validation loss | 0.0577 |
| Trainable parameters | 235,146 |

Model architecture:

```text
Input (784)
    |
Linear (784 -> 256)
    |
ReLU + Dropout (0.3)
    |
Linear (256 -> 128)
    |
ReLU + Dropout (0.3)
    |
Linear (128 -> 10)
    |
Output logits (10 classes)
```

The model.pt file contains the trained weights of this configuration.

## 12. Module 2 Conclusions

The larger MLP achieved a validation accuracy of 98.26%, compared with 97.11% for the default MLP and 92.25% for logistic regression.

The larger MLP improved validation accuracy by 6.01 percentage points compared with logistic regression and 1.15 percentage points compared with the default MLP.

Although the larger MLP contained more trainable parameters, it recorded the shortest training time among the three experiments. This result reflects the combined training configuration and cannot be attributed to the architecture alone.

## 13. Module 2 Limitations

- Multiple hyperparameters were changed simultaneously, so their individual effects cannot be determined.
- Each configuration was evaluated using a single training run.
- The official MNIST test dataset was used for validation and model selection. Therefore, the reported accuracy is not an independent final test result.

---

# Module 3: Model Deployment with FastAPI and Docker

## 1. Deployment Overview

The selected MNIST classifier from Module 2 is deployed as a REST API using FastAPI and Docker.

The deployment pipeline includes:

- Loading the trained PyTorch model
- Image preprocessing
- CPU-based model inference
- REST API endpoints
- Input validation and error handling
- Interactive Swagger documentation
- Automated API testing
- Docker containerization
- GitHub Actions continuous integration
- Docker image publishing to GHCR
- Automated continuous deployment on Jetstream2
- Application health checks and rollback protection

## 2. Deployment Environment

| Component | Configuration |
|---|---|
| Cloud platform | Jetstream2 |
| Operating system | Ubuntu 22.04 |
| Python | 3.10 |
| Machine learning framework | PyTorch |
| API framework | FastAPI |
| Application server | Uvicorn |
| Containerization | Docker |
| Automated testing | Pytest |
| Continuous integration | GitHub Actions |
| Container registry | GitHub Container Registry |
| Continuous deployment | Bash and Cron |
| Inference device | CPU |
| API version | 1.0.1 |

CPU-based inference was selected because the trained MNIST classifier is relatively small and does not require GPU acceleration for this deployment.

## 3. Model Loading

The trained model is initialized using the same architecture selected during Module 2.

```python
model = LogisticRegression(
    input_dim=784,
    output_dim=10,
    hidden_layers=[256, 128],
    dropout_rate=0.3
)
```

The trained weights are loaded from model.pt:

```python
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.to(device)
model.eval()
```

The model is placed in evaluation mode to disable training-specific behavior such as dropout.

Inference is performed using torch.inference_mode().

## 4. Image Preprocessing

Uploaded images are processed using the same normalization statistics used during training.

```python
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
```

The prediction process consists of:

1. Validate the uploaded file type and size.
2. Read the uploaded image.
3. Convert the image to grayscale.
4. Resize the image to 28 x 28 pixels.
5. Convert the image to a PyTorch tensor.
6. Normalize the image.
7. Add a batch dimension.
8. Perform model inference.
9. Apply softmax to calculate class probabilities.
10. Return the predicted digit, confidence score, and class probabilities.

## 5. API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| / | GET | Application information |
| /health | GET | Application and model health |
| /predict/ | POST | Handwritten digit prediction |
| /docs | GET | Interactive Swagger documentation |
| /openapi.json | GET | OpenAPI specification |

## 6. Run FastAPI Locally

Clone the repository if it has not already been downloaded:

```bash
git clone https://github.com/rvp-singh/mnist-mlops.git
cd mnist-mlops
```

Create and activate the virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI application:

```bash
python main.py
```

Alternatively:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open the interactive Swagger documentation:

http://localhost:8000/docs

When running the application on a remote Jetstream2 VM, forward port 8000 using VS Code Remote SSH.

## 7. Application Health Check

Run:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu"
}
```

## 8. Image Prediction

The prediction endpoint accepts MNIST-style handwritten digit images.

Use an image with a light-colored handwritten digit on a dark background for consistency with the training dataset.

Example request:

```bash
curl -X POST \
  -F "file=@digit_7.png" \
  http://localhost:8000/predict/
```

Replace digit_7.png with the actual path to the input image.

Example response:

```json
{
  "filename": "digit_7.png",
  "prediction": 7,
  "confidence": 1.0,
  "probabilities": {
    "0": 0.0,
    "1": 0.0,
    "2": 0.0,
    "3": 0.0,
    "4": 0.0,
    "5": 0.0,
    "6": 0.0,
    "7": 1.0,
    "8": 0.0,
    "9": 0.0
  }
}
```

Confidence scores and class probabilities are rounded to four decimal places.

### Prediction Using Swagger UI

1. Open http://localhost:8000/docs.
2. Expand the POST /predict/ endpoint.
3. Click Try it out.
4. Select an image using Choose File.
5. Click Execute.
6. View the prediction and confidence scores in the response body.

## 9. Input Validation and Error Handling

The API supports PNG, JPEG, and BMP uploads with a maximum file size of 5 MB.

| Condition | HTTP status code |
|---|---|
| Successful prediction | 200 |
| Invalid or corrupted image | 400 |
| Empty uploaded image | 400 |
| File exceeds size limit | 413 |
| Unsupported declared file type | 415 |
| Missing uploaded file | 422 |

Input validation prevents unsupported, empty, oversized, and corrupted images from being processed normally by the model.

## 10. Automated API Testing

The automated tests are implemented in tests/test_api.py using Pytest and FastAPI TestClient.

Run the tests:

```bash
python -m pytest tests/ -v
```

### Test Results

| Test | Result |
|---|---|
| test_home | Passed |
| test_health | Passed |
| test_valid_prediction | Passed |
| test_prediction_probabilities | Passed |
| test_missing_file | Passed |
| test_unsupported_file_type | Passed |
| test_corrupted_image | Passed |
| test_empty_image | Passed |
| test_large_file | Passed |
| test_rgb_image | Passed |

Final local test results:

- Total tests: 10
- Passed: 10
- Failed: 0
- Execution time: 3.58 seconds
- Dependency deprecation warnings: 2

All automated tests passed successfully.

The warnings were related to dependency deprecations and did not cause test failures.

## 11. Docker Containerization

The Dockerfile packages the trained model, FastAPI application, and required dependencies into a Docker image.

The image uses:

- Python 3.10-slim base image
- CPU-based PyTorch and Torchvision
- FastAPI
- Uvicorn
- Pillow
- Other required Python dependencies

The container runs the FastAPI application on port 8000.

### Build the Docker Image

```bash
docker build -t mnist-mlops:v1.0 .
```

### Run the Docker Container

```bash
docker run -d \
  --name mnist-api \
  -p 127.0.0.1:8001:8000 \
  mnist-mlops:v1.0
```

The application is mapped from container port 8000 to host port 8001.

### Verify the Docker Container

```bash
docker ps
```

Check application health:

```bash
curl http://localhost:8001/health
```

View container logs:

```bash
docker logs mnist-api
```

Open Swagger documentation:

http://localhost:8001/docs

For remote execution, forward port 8001 using VS Code Remote SSH.

### Stop the Container

```bash
docker stop mnist-api
```

### Restart the Container

```bash
docker start mnist-api
```

### Docker Image Information

| Parameter | Observed value |
|---|---|
| Image name | mnist-mlops |
| Image tag | v1.0 |
| Disk usage | 1.83 GB |
| Content size | 396 MB |
| Inference device | CPU |

The .dockerignore file excludes unnecessary local files, virtual environments, datasets, checkpoints, and experiment logs from the Docker build context.

## 12. Docker Prediction Testing

One real MNIST test image for each digit from 0 to 9 was selected to verify the deployed application.

### Generate Sample Test Images

The following script creates one sample image for each digit:

```python
from pathlib import Path
from torchvision.datasets import MNIST

output_dir = Path("data/test_images")
output_dir.mkdir(parents=True, exist_ok=True)

dataset = MNIST(
    root="./data",
    train=False,
    download=True
)

saved = set()

for image, label in dataset:
    if label not in saved:
        image.save(output_dir / f"digit_{label}.png")
        saved.add(label)

    if len(saved) == 10:
        break

print("Saved 10 MNIST test images.")
```

The generated images are stored locally and are not required to be committed to GitHub.

### Test All Ten Digits

With the Docker container running on port 8001:

```python
import requests
from pathlib import Path

correct = 0

for digit in range(10):
    path = Path(f"data/test_images/digit_{digit}.png")

    with open(path, "rb") as image:
        response = requests.post(
            "http://localhost:8001/predict/",
            files={
                "file": (path.name, image, "image/png")
            },
            timeout=30
        )

    response.raise_for_status()
    result = response.json()

    prediction = result["prediction"]
    correct += int(prediction == digit)

    print(
        f"Actual: {digit}, "
        f"Predicted: {prediction}, "
        f"Confidence: {result['confidence'] * 100:.2f}%"
    )

print(f"Correct predictions: {correct}/10")
```

### Prediction Results

| Actual digit | Original FastAPI | Docker API | Confidence |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 99.99% |
| 1 | 1 | 1 | 99.99% |
| 2 | 2 | 2 | 99.99% |
| 3 | 3 | 3 | 99.71% |
| 4 | 4 | 4 | 99.93% |
| 5 | 5 | 5 | 94.35% |
| 6 | 6 | 6 | 99.93% |
| 7 | 7 | 7 | 100.00% |
| 8 | 8 | 8 | 97.35% |
| 9 | 9 | 9 | 99.91% |

Both the original FastAPI application and the Dockerized application correctly classified all ten sample images.

| Evaluation | Result |
|---|---|
| Original FastAPI predictions | 10/10 |
| Docker predictions | 10/10 |
| Matching predictions | 100% |
| Functional sample accuracy | 100% |

The ten-image test verifies deployment functionality and consistency. It does not represent overall model accuracy.

The validation accuracy obtained during Module 2 remains 98.26%.

## 13. Continuous Integration with GitHub Actions

The continuous integration workflow is defined in:

`.github/workflows/deploy.yml`

The workflow is triggered by:

- Pushes to the main branch
- Pull requests targeting the main branch
- Manual workflow execution

The workflow consists of two jobs.

### Job 1: Automated Testing

1. Check out the GitHub repository.
2. Configure Python 3.10.
3. Install CPU-based PyTorch and required dependencies.
4. Run automated API tests using Pytest.

### Job 2: Build and Publish Docker Image

1. Check out the repository.
2. Configure Docker Buildx.
3. Authenticate with GitHub Container Registry.
4. Build the Docker image.
5. Publish the Docker image to GHCR.

The Docker build and publishing job runs only after the automated tests pass and the workflow is running on the main branch, excluding pull request events.

GitHub authentication uses the automatically provided GITHUB_TOKEN.

The published image is tagged using:

- latest
- Git commit SHA

This provides a latest release reference and commit-specific image versions.

## 14. GitHub Container Registry

The Docker image is automatically published to:

`ghcr.io/rvp-singh/mnist-mlops:latest`

Download the published image:

```bash
docker pull ghcr.io/rvp-singh/mnist-mlops:latest
```

Run the published image:

```bash
docker run -d \
  --name mnist-api-ghcr \
  --restart unless-stopped \
  -p 127.0.0.1:8002:8000 \
  ghcr.io/rvp-singh/mnist-mlops:latest
```

If the container name or port is already in use, use an available name and port or manage the existing MNIST container appropriately.

Verify application health:

```bash
curl http://localhost:8002/health
```

The GitHub-generated image was successfully downloaded, started, and tested on Jetstream2.

## 15. Continuous Deployment on Jetstream2

Continuous deployment is implemented using a pull-based deployment approach.

GitHub Actions automatically publishes the Docker image to GHCR. A scheduled deployment script running on Jetstream2 checks for updated images every five minutes.

The deployment script is located at:

`scripts/deploy.sh`

### Deployment Script Functionality

The script performs the following operations:

1. Prevent overlapping deployment executions using a file lock.
2. Download the latest Docker image from GHCR.
3. Identify the current running image.
4. Compare the current and latest Docker image IDs.
5. Skip deployment if the current image is up to date and healthy.
6. Stop and preserve the previous container before replacement.
7. Start the updated container.
8. Perform application health checks.
9. Remove the backup container after successful deployment.
10. Attempt to restore the previous container if deployment fails.

The deployment script manages only the MNIST container named mnist-api-ghcr.

Other existing containers on Jetstream2 are not modified.

### Run the Deployment Script Manually

Make the script executable:

```bash
chmod +x scripts/deploy.sh
```

Check the script syntax:

```bash
bash -n scripts/deploy.sh
```

Run the deployment script:

```bash
./scripts/deploy.sh
```

If the application is already running the latest image, the script reports:

```text
Application is already up to date and healthy.
```

## 16. Automatic Deployment Scheduling

Cron is used to execute the deployment script every five minutes.

Create a directory for deployment logs:

```bash
mkdir -p "$HOME/mnist-deployment-logs"
```

Open the user crontab:

```bash
crontab -e
```

Add the following entry as a single line:

```cron
*/5 * * * * /bin/bash /absolute/path/to/mnist-mlops/scripts/deploy.sh >> "$HOME/mnist-deployment-logs/deploy.log" 2>&1
```

Replace the example repository path with the actual absolute path on the deployment server.

The deployment server must have Docker, Bash, Curl, Flock, and Cron available. The user running the script must have Docker access.

Verify the Cron service:

```bash
systemctl is-active cron
```

Verify the scheduled task:

```bash
crontab -l
```

Monitor deployment logs:

```bash
tail -n 40 "$HOME/mnist-deployment-logs/deploy.log"
```

The scheduled script automatically checks for updated images without requiring direct SSH access from GitHub Actions.

## 17. CI/CD Pipeline Architecture

```text
Developer Pushes Code to GitHub
              |
              v
       GitHub Actions
              |
              v
      Install Dependencies
              |
              v
       Run Pytest Tests
              |
              v
      Build Docker Image
              |
              v
      Publish Image to GHCR
              |
              v
     Jetstream2 Cron Scheduler
              |
              v
      Pull Latest Docker Image
              |
              v
       Compare Image IDs
              |
       +------+------+
       |             |
   Same Image     New Image
       |             |
       v             v
  Check Health   Backup Old Container
       |             |
       |             v
       |        Deploy New Container
       |             |
       |             v
       |        Application Health Check
       |             |
       |      +------+------+
       |      |             |
       |   Healthy        Failed
       |      |             |
       |      v             v
       |   Complete      Attempt Rollback
       |   Deployment
       |      |
       +------+
              |
              v
      FastAPI Prediction Service
```

## 18. CI/CD Verification

The CI/CD pipeline was verified through three successful GitHub Actions workflow runs.

| Workflow | Result |
|---|---|
| Initial FastAPI, Docker, and CI pipeline | Passed |
| Automated deployment script update | Passed |
| API version update | Passed |

Workflow execution history:

https://github.com/rvp-singh/mnist-mlops/actions

Initial successful workflow:

https://github.com/rvp-singh/mnist-mlops/actions/runs/47486870795

### Automatic Deployment Experiment

To verify continuous deployment, the FastAPI application version was changed from 1.0.0 to 1.0.1.

The updated source code was committed and pushed to GitHub.

GitHub Actions automatically:

1. Installed dependencies.
2. Ran the automated tests.
3. Built a new Docker image.
4. Published the updated image to GHCR.

The scheduled Jetstream2 deployment script automatically:

1. Downloaded the updated Docker image.
2. Detected the changed image ID.
3. Replaced the running MNIST container.
4. Verified application health.
5. Removed the previous backup container.

No manual container restart was performed during this deployment experiment.

### Docker Image Version Verification

| Parameter | Image ID prefix |
|---|---|
| Previous deployed image | 5fcde983281f |
| Updated deployed image | 7d59f780da35 |

The changed image ID confirmed that the running container was automatically replaced.

### Deployment Log

The deployment log recorded:

```text
Deploying latest image...
Deployment successful.
```

The following scheduled execution confirmed:

```text
Application is already up to date and healthy.
```

Temporary connection reset messages occurred while the new application was starting. The subsequent health check passed successfully.

### API Version Verification

The deployed API version was verified using:

```bash
curl --noproxy '*' -fsS \
  http://127.0.0.1:8002/openapi.json | \
  python -c "import sys,json; print(json.load(sys.stdin)['info']['version'])"
```

Verified output:

```text
1.0.1
```

The version was also verified inside the running Docker container and through the Swagger interface.

## 19. Final Deployment Verification

The automatically deployed API was tested through Swagger UI using digit_7.png.

The Swagger interface was accessed through the forwarded port:

http://localhost:8002/docs

### Final Prediction Result

```json
{
  "filename": "digit_7.png",
  "prediction": 7,
  "confidence": 1.0,
  "probabilities": {
    "0": 0.0,
    "1": 0.0,
    "2": 0.0,
    "3": 0.0,
    "4": 0.0,
    "5": 0.0,
    "6": 0.0,
    "7": 1.0,
    "8": 0.0,
    "9": 0.0
  }
}
```

### Final Verification Summary

| Component | Result |
|---|---|
| Model loading | Successful |
| FastAPI deployment | Successful |
| Automated API tests | 10/10 passed |
| Docker prediction testing | 10/10 correct |
| GitHub Actions verification runs | 3/3 passed |
| Docker image publishing | Successful |
| GHCR image download | Successful |
| Cron scheduling | Successful |
| Automatic container replacement | Successful |
| Application health | Healthy |
| Deployed API version | 1.0.1 |
| Swagger accessibility | Successful |
| Final input image | digit_7.png |
| Actual digit | 7 |
| Predicted digit | 7 |
| Reported confidence | 100% |
| HTTP response | 200 OK |

These results demonstrate successful end-to-end integration of model deployment, containerization, continuous integration, and continuous deployment.

## 20. Deployment Port Configuration

Three application configurations were used during development and testing.

| Host port | Application |
|---|---|
| 8000 | Original FastAPI application |
| 8001 | Manually built Docker container |
| 8002 | Automatically deployed GHCR Docker container |

The final automatically deployed application uses host port 8002.

Docker ports 8001 and 8002 are bound to the loopback interface for local access.

For browser access from a remote computer, forward the corresponding port using VS Code Remote SSH.

## 21. Module 3 Limitations

- The API is designed for MNIST-style handwritten digit images.
- Performance on arbitrary photographs and non-MNIST images has not been evaluated.
- The ten-image prediction test verifies functionality and is not an independent model accuracy evaluation.
- Prediction confidence does not guarantee correctness.
- Docker inference runs on the CPU.
- Container replacement may cause brief application downtime.
- Rollback protection is implemented but has not been experimentally tested.
- Continuous deployment requires the Jetstream2 VM and Cron service to remain active.
- The deployment script checks for updates every five minutes rather than deploying immediately after a GitHub push.
- The Dockerized application is bound to localhost and is not configured as a public production service.
- Python dependencies are not fully version-pinned.
- Swagger does not define an explicit prediction response schema, although the actual JSON prediction response has been verified.
- The upload size check limits the file read by the application but is not a complete production-level request size restriction.

## 22. Module 3 Conclusion

The trained MNIST classifier was successfully deployed using FastAPI and Docker.

All ten automated API tests passed, and both the original FastAPI application and Dockerized application correctly classified all ten selected MNIST sample images.

GitHub Actions successfully automated testing, Docker image building, and image publishing to GitHub Container Registry.

A pull-based continuous deployment mechanism was implemented on Jetstream2 using a Bash deployment script and Cron scheduling.

The continuous deployment pipeline successfully updated the application from version 1.0.0 to 1.0.1 without a manual container restart.

The final deployed application was verified using health checks, terminal-based predictions, and the interactive Swagger interface.

---

# Overall Project Conclusion

This project demonstrates an end-to-end MLOps workflow covering:

- Data preprocessing
- Machine learning model training
- Hyperparameter experimentation
- Experiment tracking and monitoring
- Model evaluation and selection
- Model versioning
- Automated report generation
- REST API deployment
- Docker containerization
- Automated software testing
- Continuous integration
- Container registry publishing
- Continuous deployment
- Application health monitoring

The selected larger MLP achieved a validation accuracy of 98.26% with 235,146 trainable parameters.

The model was successfully deployed using FastAPI and Docker. The GitHub Actions and Jetstream2 deployment pipeline demonstrated automatic testing, image publishing, and application updates.

## Future Improvements

Potential improvements include:

- Independent model evaluation using an additional test dataset
- Automated rollback testing
- Explicit API response schemas
- Fully version-pinned dependencies
- Production-level authentication and HTTPS
- API latency and throughput benchmarking
- Continuous monitoring of model performance
- Data drift and model drift detection
- Automated model retraining
- Zero-downtime deployment strategies

## Author

Ravi Prakash Singh

Iowa State University
