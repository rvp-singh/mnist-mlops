"""
Generate a W&B report programmatically from the runs in the project.

Usage:
    python make_report.py --entity <your-wandb-username> [--project mnist-mlops]

Prints the report URL - paste it into README.md.
"""
import argparse

import wandb_workspaces.reports.v2 as wr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entity", required=True, help="your W&B username or team")
    p.add_argument("--project", default="mnist-mlops")
    args = p.parse_args()

    runset = wr.Runset(entity=args.entity, project=args.project, name="All runs")

    def grid(*panels):
        return wr.PanelGrid(runsets=[runset], panels=list(panels))

    report = wr.Report(
        entity=args.entity,
        project=args.project,
        title="MNIST Classifier - Training & Experiment Tracking",
        description="Module 2 assignment: PyTorch MNIST classifier tracked with Weights & Biases.",
        blocks=[
            wr.H1("Overview"),
            wr.P("An MLP (logistic regression extended with hidden layers and dropout) trained on MNIST. "
                 "Each run below is a different architecture / hyperparameter configuration."),

            wr.H2("Training: loss, gradient norm, learning rate"),
            grid(
                wr.LinePlot(title="Training loss (per batch)", y=["train/loss"]),
                wr.LinePlot(title="Gradient L2 norm", y=["train/grad_norm"]),
                wr.LinePlot(title="Learning rate", y=["train/learning_rate"]),
                wr.LinePlot(title="Train vs val loss (per epoch)", x="epoch",
                            y=["train/epoch_loss", "val/loss"]),
            ),

            wr.H2("Validation metrics"),
            grid(
                wr.LinePlot(title="Validation accuracy", x="epoch", y=["val/accuracy"]),
                wr.LinePlot(title="Precision / recall / F1 (macro)", x="epoch",
                            y=["val/precision_macro", "val/recall_macro", "val/f1_macro"]),
                wr.BarPlot(title="Best validation accuracy by run", metrics=["val/accuracy"]),
            ),

            wr.H2("Hyperparameter comparison"),
            grid(
                wr.ParallelCoordinatesPlot(columns=[
                    wr.ParallelCoordinatesPlotColumn(metric="c::learning_rate"),
                    wr.ParallelCoordinatesPlotColumn(metric="c::batch_size"),
                    wr.ParallelCoordinatesPlotColumn(metric="c::dropout_rate"),
                    wr.ParallelCoordinatesPlotColumn(metric="val/accuracy"),
                ]),
            ),

            wr.H2("Sample predictions"),
            grid(wr.MediaBrowser(media_keys=["predictions/samples"], num_columns=5)),
            wr.P("The per-epoch prediction table (predictions/table) and confusion matrix "
                 "(val/confusion_matrix) are also logged in each run's workspace."),

            wr.H2("Conclusions"),
            wr.P("Fill in: which configuration performed best and why."),
        ],
    )
    report.save()
    print("Report URL:", report.url)


if __name__ == "__main__":
    main()
