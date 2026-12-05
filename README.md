
# MNIST Classifier: Model Training and Experiment Tracking

Module 2 assignment for the MLOps course at Iowa State University.

This project implements a handwritten digit classifier using PyTorch and the MNIST dataset. Weights & Biases (W&B) is used for experiment tracking, performance monitoring, model versioning, and automated report generation.

## Project Links

- [GitHub Repository](https://github.com/rvp-singh/mnist-mlops)
- [Weights & Biases Project](https://forge.coreweave.com/wandb/rvsingh5863-iowa-state-university/mnist-mlops)
- [Final W&B Report](https://forge.coreweave.com/wandb/rvsingh5863-iowa-state-university/mnist-mlops/reports/MNIST-Classifier---Training-&-Experiment-Tracking--VmlldzoxODQwOTUzNA==)

## Project Overview

| File | Description |
|---|---|
| train.py | Model implementation, training, evaluation, and experiment tracking |
| model.pt | Trained weights of the selected model |
| requirements.txt | Python dependencies |
| make_report.py | Automated W&B report generation |
| sweep.yaml | Configuration for optional hyperparameter sweeps |
| README.md | Project documentation and execution instructions |

## Dataset

The MNIST dataset contains grayscale images of handwritten digits from 0 to 9.

- Training images: 60,000
- Validation images: 10,000 from the official MNIST test split
- Image dimensions: 28 x 28 pixels
- Input features: 784
- Output classes: 10
- Normalization mean: 0.1307
- Normalization standard deviation: 0.3081

The dataset is downloaded automatically during training.

## Model Architecture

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

## Training Environment

- Platform: Jetstream2
- Operating system: Ubuntu 22.04
- Python: 3.10
- Framework: PyTorch
- GPU: NVIDIA GRID A100X-20C
- GPU memory: 20 GB
- Experiment tracking: Weights & Biases
- Random seed: 42

## Installation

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

Authenticate with Weights & Biases:

```bash
wandb login
```

## Model Training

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

## Hyperparameter Comparison

| Parameter | Default MLP | Logistic Regression | Larger MLP |
|---|---:|---:|---:|
| Hidden layers | [128, 64] | None | [256, 128] |
| Learning rate | 0.01 | 0.01 | 0.001 |
| Batch size | 64 | 64 | 128 |
| Dropout | 0.2 | Not applied | 0.3 |
| Epochs | 10 | 10 | 10 |
| Trainable parameters | 109,386 | 7,850 | 235,146 |

## Experimental Results

| Metric | Default MLP | Logistic Regression | Larger MLP |
|---|---:|---:|---:|
| Validation accuracy | 97.11% | 92.25% | **98.26%** |
| Validation loss | 0.1226 | 0.3113 | **0.0577** |
| Macro precision | 97.08% | 92.22% | **98.26%** |
| Macro recall | 97.09% | 92.13% | **98.23%** |
| Macro F1-score | 97.08% | 92.15% | **98.24%** |
| Training time (s) | 134.15 | 126.59 | **122.55** |

## Experiment Tracking and Monitoring

The following information is recorded in Weights & Biases:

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

## Automated W&B Report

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

## Optional Hyperparameter Sweep

A sweep configuration is provided for additional experiments.

```bash
wandb sweep sweep.yaml
wandb agent <entity>/mnist-mlops/<sweep-id> --count 8
```

The three reported experiments were performed manually using different model configurations.

## Selected Model for Deployment

The larger MLP was selected for deployment in Module 3 because it achieved the highest validation accuracy and lowest validation loss among the three tested configurations.

Selected model configuration:

- Input dimension: 784
- Hidden layers: [256, 128]
- Output dimension: 10
- Dropout rate: 0.3
- Learning rate: 0.001
- Batch size: 128
- Validation accuracy: 98.26%
- Trainable parameters: 235,146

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

## Conclusions

The larger MLP achieved a validation accuracy of 98.26%, compared with 97.11% for the default MLP and 92.25% for logistic regression.

The larger MLP improved validation accuracy by 6.01 percentage points compared with logistic regression and 1.15 percentage points compared with the default MLP.

Although the larger MLP contained more trainable parameters, it recorded the shortest training time among the three experiments. This result reflects the combined training configuration and cannot be attributed to the architecture alone.

## Limitations

- Multiple hyperparameters were changed simultaneously, so their individual effects cannot be determined.
- Each configuration was evaluated using a single training run.
- The official MNIST test dataset was used for validation and model selection. Therefore, the reported accuracy is not an independent final test result.

## Future Work

The selected model will be deployed using FastAPI and Docker in Module 3.

## Author

Ravi Prakash Singh

Iowa State University
