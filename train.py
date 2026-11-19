"""
Module 2 Assignment: Model Training and Experiment Tracking
Train an MNIST classifier in PyTorch and monitor it with Weights & Biases.

Usage:
    python train.py                                   # default config
    python train.py --hidden-layers 256 128 --dropout 0.3 --lr 0.001
    wandb sweep sweep.yaml && wandb agent <sweep-id>  # hyperparameter search
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_recall_fscore_support
from torchvision import datasets, transforms

import wandb

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
CLASS_NAMES = [str(i) for i in range(10)]


# --------------------------------------------------------------------------
# 1. Model
# --------------------------------------------------------------------------
class LogisticRegression(nn.Module):
    """Multinomial logistic regression, optionally extended with hidden layers
    (Linear -> ReLU -> Dropout) to become an MLP. With hidden_layers=[] it is
    plain logistic regression."""

    def __init__(self, input_dim, output_dim, hidden_layers=(128, 64), dropout_rate=0.2):
        super(LogisticRegression, self).__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_layers:
            layers += [nn.Linear(prev_dim, h), nn.ReLU(), nn.Dropout(dropout_rate)]
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))  # logits; CrossEntropyLoss applies softmax
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # flatten 28x28 -> 784
        return self.net(x)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="MNIST training with W&B tracking")
    p.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden-layers", type=int, nargs="*", default=[128, 64])
    p.add_argument("--dropout", dest="dropout_rate", type=float, default=0.2)
    p.add_argument("--lr-step-size", type=int, default=3, help="StepLR: decay LR every N epochs")
    p.add_argument("--lr-gamma", type=float, default=0.5, help="StepLR: LR multiplier")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-interval", type=int, default=50, help="log batch metrics every N batches")
    p.add_argument("--project", default="mnist-mlops")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def unnormalize(img_tensor):
    """Undo MNIST normalisation so images display correctly in W&B."""
    img = img_tensor.detach().cpu() * MNIST_STD + MNIST_MEAN
    return img.clamp(0, 1).squeeze().numpy()


# --------------------------------------------------------------------------
# 2. Visualise sample predictions
# --------------------------------------------------------------------------
def log_predictions(model, data, target, num_samples=10, epoch=None):
    """Log a W&B table (image, prediction, label, confidence, correct) plus an
    image gallery of sample predictions."""
    model.eval()
    device = next(model.parameters()).device
    data, target = data[:num_samples].to(device), target[:num_samples].to(device)
    with torch.no_grad():
        probs = torch.softmax(model(data), dim=1)
    conf, preds = probs.max(dim=1)

    table = wandb.Table(columns=["image", "prediction", "label", "confidence", "correct"])
    images = []
    for img, p, t, c in zip(data, preds, target, conf):
        p, t, c = p.item(), t.item(), c.item()
        wb_img = wandb.Image(unnormalize(img), caption=f"pred: {p} | true: {t} | conf: {c:.2f}")
        table.add_data(wb_img, p, t, round(c, 4), p == t)
        images.append(wb_img)

    payload = {"predictions/table": table, "predictions/samples": images}
    if epoch is not None:
        payload["epoch"] = epoch
    wandb.log(payload)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item() * data.size(0)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            n += data.size(0)
            all_preds.append(pred.cpu())
            all_targets.append(target.cpu())
    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    return total_loss / n, correct / n, preds, targets


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    args = parse_args()

    # Hyperparameters to experiment with
    config = {
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_layers": args.hidden_layers,
        "dropout_rate": args.dropout_rate,
        "lr_step_size": args.lr_step_size,
        "lr_gamma": args.lr_gamma,
        "optimizer": "Adam",
        "seed": args.seed,
    }

    # Initialize wandb (when launched by a sweep agent, sweep values override these)
    run = wandb.init(project=args.project, name=args.run_name, config=config)
    config = wandb.config  # read values as config.batch_size, etc.
    set_seed(config.seed)
    device = get_device()
    wandb.config.update({"device": str(device)}, allow_val_change=True)

    # Epoch-level metrics are plotted against "epoch"; batch metrics against the global step
    wandb.define_metric("epoch")
    for key in ("val/*", "train/epoch_*", "lr/epoch", "predictions/*", "time/*"):
        wandb.define_metric(key, step_metric="epoch")
    wandb.define_metric("val/accuracy", step_metric="epoch", summary="max")
    wandb.define_metric("val/loss", step_metric="epoch", summary="min")

    # Load and preprocess data
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))])
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    pin = device.type == "cuda"
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, pin_memory=pin)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, pin_memory=pin)

    # Initialize model, loss, optimizer and LR scheduler
    model = LogisticRegression(
        input_dim=28 * 28,
        output_dim=10,
        hidden_layers=list(config.hidden_layers),
        dropout_rate=config.dropout_rate,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    wandb.config.update({"num_parameters": n_params}, allow_val_change=True)
    print(model)
    print(f"Trainable parameters: {n_params:,} | device: {device}")

    # Log gradients and parameter histograms
    wandb.watch(model, criterion, log="all", log_freq=100)

    # Fixed batch for prediction visualisation so it is comparable across epochs
    vis_data, vis_target = next(iter(test_loader))

    best_acc = 0.0
    train_start = time.time()

    # Training loop
    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_start = time.time()
        running_loss, running_correct, seen = 0.0, 0, 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            # Total gradient L2 norm (max_norm=inf => measure only, no clipping)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
            optimizer.step()

            batch_correct = (output.argmax(dim=1) == target).sum().item()
            running_loss += loss.item() * data.size(0)
            running_correct += batch_correct
            seen += data.size(0)

            if batch_idx % args.log_interval == 0:
                wandb.log({
                    "train/loss": loss.item(),
                    "train/batch_accuracy": batch_correct / data.size(0),
                    "train/grad_norm": grad_norm.item(),
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                    "train/epoch_progress": epoch - 1 + batch_idx / len(train_loader),
                })

        train_loss, train_acc = running_loss / seen, running_correct / seen
        epoch_time = time.time() - epoch_start

        # Validation
        val_loss, val_acc, preds, targets = evaluate(model, test_loader, criterion, device)
        precision, recall, f1, _ = precision_recall_fscore_support(targets, preds, average="macro", zero_division=0)
        per_class_p, per_class_r, _, _ = precision_recall_fscore_support(targets, preds, average=None, zero_division=0)

        metrics = {
            "epoch": epoch,
            "train/epoch_loss": train_loss,
            "train/epoch_accuracy": train_acc,
            "val/loss": val_loss,
            "val/accuracy": val_acc,
            "val/precision_macro": precision,
            "val/recall_macro": recall,
            "val/f1_macro": f1,
            "lr/epoch": optimizer.param_groups[0]["lr"],
            "time/epoch_seconds": epoch_time,
        }
        for c in range(10):
            metrics[f"val/precision_class_{c}"] = per_class_p[c]
            metrics[f"val/recall_class_{c}"] = per_class_r[c]
        metrics["val/confusion_matrix"] = wandb.plot.confusion_matrix(
            y_true=targets.tolist(), preds=preds.tolist(), class_names=CLASS_NAMES,
            title=f"Confusion matrix (epoch {epoch})",
        )
        wandb.log(metrics)

        # Visualise sample predictions at the end of each epoch
        log_predictions(model, vis_data, vis_target, num_samples=10, epoch=epoch)

        print(f"Epoch {epoch:2d}/{config.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} P {precision:.4f} R {recall:.4f} F1 {f1:.4f} | "
              f"lr {optimizer.param_groups[0]['lr']:.5f} | {epoch_time:.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pt")

        scheduler.step()

    # Save final weights (required by the assignment)
    torch.save(model.state_dict(), "model.pt")
    wandb.run.summary["best_val_accuracy"] = best_acc
    wandb.run.summary["total_train_seconds"] = time.time() - train_start

    # Model versioning: each run logs a new version of the "mnist-classifier" artifact
    artifact = wandb.Artifact(
        name="mnist-classifier",
        type="model",
        description="MLP / logistic-regression MNIST classifier",
        metadata={**dict(config), "final_val_accuracy": val_acc, "best_val_accuracy": best_acc},
    )
    artifact.add_file("model.pt")
    artifact.add_file("best_model.pt")
    run.log_artifact(artifact, aliases=["latest", f"acc-{val_acc:.4f}"])

    print(f"Done. Final val acc {val_acc:.4f}, best {best_acc:.4f}. Weights saved to model.pt")
    wandb.finish()


if __name__ == "__main__":
    main()
