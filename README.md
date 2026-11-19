# MNIST Classifier: Model Training and Experiment Tracking

Module 2 assignment for the MLOps course. A PyTorch MNIST classifier, trained and monitored with
[Weights & Biases](https://wandb.ai).

**W&B report:** <PASTE_REPORT_URL_HERE>
**W&B project:** <https://wandb.ai/PASTE_ENTITY/mnist-mlops>

## Project overview

| File | Purpose |
|---|---|
| `train.py` | Trains the model, logs everything to W&B, saves `model.pt` |
| `model.pt` | Trained weights from the final run (`torch.save(model.state_dict(), "model.pt")`) |
| `sweep.yaml` | W&B sweep for hyperparameter search |
| `make_report.py` | Builds the W&B report automatically from the project's runs |
| `requirements.txt` | Python dependencies |

### Model
`LogisticRegression(input_dim=784, output_dim=10, hidden_layers=[128, 64], dropout_rate=0.2)`:
the 28x28 image is flattened, passed through `Linear -> ReLU -> Dropout` blocks for each hidden layer,
then a final `Linear` layer that outputs 10 logits. With `hidden_layers=[]` it is plain multinomial
logistic regression. Trained with Adam, cross-entropy loss and a StepLR schedule (LR halves every 3 epochs).

### What is logged to W&B
- **Config:** all hyperparameters, device, number of parameters
- **Per batch:** training loss, batch accuracy, total gradient L2 norm, learning rate
- **`wandb.watch`:** gradient and parameter histograms for every layer
- **Per epoch:** train/val loss and accuracy, macro precision / recall / F1, per-class precision and
  recall, confusion matrix, learning rate, epoch time
- **Sample predictions:** a table and an image gallery of 10 test images with prediction, label and
  confidence, logged every epoch on the same fixed batch so you can see the model improve
- **Model versioning:** `model.pt` and `best_model.pt` are logged as versions of the
  `mnist-classifier` model artifact, tagged with their accuracy

## Running locally

```bash
git clone <this-repo-url>
cd <repo>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
wandb login                                         # paste your API key from https://wandb.ai/authorize

python train.py                                     # default config
```

Override hyperparameters from the command line:

```bash
python train.py --lr 0.001 --hidden-layers 256 128 --dropout 0.3 --batch-size 128 --run-name mlp-256-128
python train.py --lr 0.01 --hidden-layers --run-name logreg-baseline   # no hidden layers
```

MNIST is downloaded automatically to `./data`. Runs on GPU (CUDA or Apple MPS) when available,
otherwise on CPU (around 15 s per epoch).

### Hyperparameter sweep

```bash
wandb sweep sweep.yaml
wandb agent <entity>/mnist-mlops/<sweep-id> --count 8
```

### Generate the report

```bash
python make_report.py --entity <your-wandb-username>
```

This prints the report URL; that URL is the one at the top of this README.

## Experiments and results

| Run | Hidden layers | LR | Dropout | Batch | Val accuracy |
|---|---|---|---|---|---|
| logreg-baseline | – | 0.01 | – | 64 | _fill in_ |
| default | 128, 64 | 0.01 | 0.2 | 64 | _fill in_ |
| mlp-256-128 | 256, 128 | 0.001 | 0.3 | 128 | _fill in_ |

_Findings: fill in which configuration did best and why._
