"""
MNIST Classifier - Training and Experiment Tracking
Automated Weights & Biases report generation.
"""

import argparse
import wandb_workspaces.reports.v2 as wr


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", default="mnist-mlops")

    args = parser.parse_args()

    runset = wr.Runset(
        entity=args.entity,
        project=args.project,
        name="All runs"
    )

    def grid(*panels):
        return wr.PanelGrid(
            runsets=[runset],
            panels=list(panels)
        )

    report = wr.Report(
        entity=args.entity,
        project=args.project,

        title="MNIST Classifier - Training & Experiment Tracking",

        description=(
            "Module 2 assignment: PyTorch MNIST classifier "
            "tracked with Weights & Biases."
        ),

        blocks=[

            # ==========================================
            # 1. Overview
            # ==========================================

            wr.H1("Overview"),

            wr.P(
                "This project investigates handwritten digit "
                "classification using the MNIST dataset and PyTorch. "
                "Three model configurations were trained and evaluated "
                "using different network architectures and "
                "hyperparameters. Weights & Biases was used for "
                "experiment tracking, performance monitoring, "
                "and model comparison."
            ),

            wr.P(
                "All three experiments were trained for 10 epochs "
                "using the Adam optimizer and CrossEntropyLoss. "
                "Training was performed using a CUDA-enabled GPU."
            ),

            # ==========================================
            # 2. Experimental Configurations
            # ==========================================

            wr.H2("Experimental Configurations"),

            wr.P(
                "Experiment 1 - Default MLP: Hidden layers of "
                "128 and 64 neurons, learning rate of 0.01, "
                "dropout of 0.2, batch size of 64, and 10 epochs."
            ),

            wr.P(
                "Experiment 2 - Logistic Regression: No hidden "
                "layers, learning rate of 0.01, batch size of 64, "
                "and 10 epochs. Dropout was not applied because "
                "the model has no hidden layers."
            ),

            wr.P(
                "Experiment 3 - Larger MLP: Hidden layers of "
                "256 and 128 neurons, learning rate of 0.001, "
                "dropout of 0.3, batch size of 128, and 10 epochs."
            ),

            # ==========================================
            # 3. Training Performance
            # ==========================================

            wr.H2("Training Performance"),

            wr.P(
                "The following plots show training loss, "
                "gradient norm, learning rate, training accuracy, "
                "and training and validation loss."
            ),

            grid(

                wr.LinePlot(
                    title="Training Loss per Batch",
                    y=["train/loss"]
                ),

                wr.LinePlot(
                    title="Gradient L2 Norm",
                    y=["train/grad_norm"]
                ),

                wr.LinePlot(
                    title="Learning Rate",
                    y=["train/learning_rate"]
                ),

                wr.LinePlot(
                    title="Training vs Validation Loss",
                    x="epoch",
                    y=["train/epoch_loss", "val/loss"]
                ),

                wr.LinePlot(
                    title="Training Accuracy",
                    x="epoch",
                    y=["train/epoch_accuracy"]
                ),

                wr.LinePlot(
                    title="Learning Rate per Epoch",
                    x="epoch",
                    y=["lr/epoch"]
                ),

            ),

            # ==========================================
            # 4. Validation Metrics
            # ==========================================

            wr.H2("Validation Metrics"),

            wr.P(
                "Validation accuracy, loss, macro precision, "
                "macro recall, and macro F1-score were recorded "
                "to compare classification performance."
            ),

            grid(

                wr.LinePlot(
                    title="Validation Accuracy",
                    x="epoch",
                    y=["val/accuracy"]
                ),

                wr.LinePlot(
                    title="Validation Loss",
                    x="epoch",
                    y=["val/loss"]
                ),

                wr.LinePlot(
                    title="Precision, Recall and F1-Score",
                    x="epoch",
                    y=[
                        "val/precision_macro",
                        "val/recall_macro",
                        "val/f1_macro"
                    ]
                ),

                wr.BarPlot(
                    title="Best Validation Accuracy by Run",
                    metrics=["best_val_accuracy"]
                ),

            ),

            # ==========================================
            # 5. Computational Performance
            # ==========================================

            wr.H2("Computational Performance"),

            wr.P(
                "Training time per epoch and total training time "
                "were recorded to compare computational performance."
            ),

            grid(

                wr.LinePlot(
                    title="Training Time per Epoch",
                    x="epoch",
                    y=["time/epoch_seconds"]
                ),

                wr.BarPlot(
                    title="Total Training Time in Seconds",
                    metrics=["total_train_seconds"]
                ),

            ),

            # ==========================================
            # 6. Hyperparameter Comparison
            # ==========================================

            wr.H2("Hyperparameter Comparison"),

            wr.P(
                "The following visualizations compare learning "
                "rate, batch size, configured dropout, model "
                "complexity, and validation accuracy."
            ),

            wr.P(
                "Hyperparameter values were copied from the original "
                "run configurations into summary fields after training "
                "to support report visualization. Original training "
                "results and model configurations remain unchanged."
            ),

            # Restored parallel coordinates plot

            grid(

                wr.ParallelCoordinatesPlot(
                    columns=[

                        wr.ParallelCoordinatesPlotColumn(
                            metric=wr.SummaryMetric(
                                "hp_learning_rate"
                            ),
                            display_name="Learning Rate"
                        ),

                        wr.ParallelCoordinatesPlotColumn(
                            metric=wr.SummaryMetric(
                                "hp_batch_size"
                            ),
                            display_name="Batch Size"
                        ),

                        wr.ParallelCoordinatesPlotColumn(
                            metric=wr.SummaryMetric(
                                "hp_dropout_rate"
                            ),
                            display_name="Configured Dropout"
                        ),

                        wr.ParallelCoordinatesPlotColumn(
                            metric=wr.SummaryMetric(
                                "hp_num_parameters"
                            ),
                            display_name="Trainable Parameters"
                        ),

                        wr.ParallelCoordinatesPlotColumn(
                            metric=wr.SummaryMetric(
                                "best_val_accuracy"
                            ),
                            display_name="Validation Accuracy"
                        ),

                    ]
                ),

            ),

            # Additional hyperparameter bar charts

            grid(

                wr.BarPlot(
                    title="Learning Rate Comparison",
                    metrics=["hp_learning_rate"]
                ),

                wr.BarPlot(
                    title="Batch Size Comparison",
                    metrics=["hp_batch_size"]
                ),

                wr.BarPlot(
                    title="Configured Dropout Comparison",
                    metrics=["hp_dropout_rate"]
                ),

                wr.BarPlot(
                    title="Trainable Parameters Comparison",
                    metrics=["hp_num_parameters"]
                ),

            ),

            wr.P(
                "The logistic regression run has a configured "
                "dropout value of 0.2, but dropout is not applied "
                "because the model has no hidden layers."
            ),

            wr.P(
                "Default MLP: Hidden layers = [128, 64], "
                "learning rate = 0.01, batch size = 64, "
                "dropout = 0.2, trainable parameters = 109386, "
                "validation accuracy = 97.11%."
            ),

            wr.P(
                "Logistic Regression: Hidden layers = [], "
                "learning rate = 0.01, batch size = 64, "
                "dropout = not applied, trainable parameters = 7850, "
                "validation accuracy = 92.25%."
            ),

            wr.P(
                "Larger MLP: Hidden layers = [256, 128], "
                "learning rate = 0.001, batch size = 128, "
                "dropout = 0.3, trainable parameters = 235146, "
                "validation accuracy = 98.26%."
            ),

            # ==========================================
            # 7. Sample Predictions
            # ==========================================

            wr.H2("Sample Predictions"),

            wr.P(
                "Sample MNIST images and their predicted labels "
                "were recorded during training to visually "
                "evaluate classification performance."
            ),

            grid(

                wr.MediaBrowser(
                    media_keys=["predictions/samples"],
                    num_columns=5
                ),

            ),

            wr.P(
                "The prediction table (predictions/table) contains "
                "sample images, predicted labels, actual labels, "
                "confidence scores, and prediction correctness."
            ),

            wr.P(
                "The confusion matrix (val/confusion_matrix) "
                "is available in each run's workspace."
            ),

            # ==========================================
            # 8. Experimental Results
            # ==========================================

            wr.H2("Experimental Results"),

            wr.P(
                "Experiment 1 - Default MLP: "
                "Validation accuracy = 97.11%, "
                "validation loss = 0.1226, "
                "precision = 97.08%, "
                "recall = 97.09%, "
                "F1-score = 97.08%, "
                "training time = 134.15 seconds."
            ),

            wr.P(
                "Experiment 2 - Logistic Regression: "
                "Validation accuracy = 92.25%, "
                "validation loss = 0.3113, "
                "precision = 92.22%, "
                "recall = 92.13%, "
                "F1-score = 92.15%, "
                "training time = 126.59 seconds."
            ),

            wr.P(
                "Experiment 3 - Larger MLP: "
                "Validation accuracy = 98.26%, "
                "validation loss = 0.0577, "
                "precision = 98.26%, "
                "recall = 98.23%, "
                "F1-score = 98.24%, "
                "training time = 122.55 seconds."
            ),

            # ==========================================
            # 9. Conclusions
            # ==========================================

            wr.H2("Conclusions"),

            wr.P(
                "The logistic regression model achieved 92.25% "
                "validation accuracy, while the default MLP "
                "achieved 97.11%. The larger MLP achieved the "
                "highest validation accuracy of 98.26% and "
                "the lowest validation loss of 0.0577."
            ),

            wr.P(
                "The larger MLP improved validation accuracy "
                "by 6.01 percentage points compared with logistic "
                "regression and by 1.15 percentage points "
                "compared with the default MLP."
            ),

            wr.P(
                "Although the larger MLP contained more trainable "
                "parameters, it recorded the shortest total "
                "training time of 122.55 seconds. This result "
                "reflects the combined training configuration "
                "and should not be attributed to architecture alone."
            ),

            wr.P(
                "Based on the experimental results, the larger "
                "MLP with hidden layers of 256 and 128 neurons, "
                "learning rate of 0.001, dropout of 0.3, "
                "and batch size of 128 was selected for "
                "deployment using FastAPI and Docker in Module 3."
            ),

            # ==========================================
            # 10. Limitations
            # ==========================================

            wr.H2("Limitations"),

            wr.P(
                "Multiple hyperparameters were changed together, "
                "so the individual contribution of each "
                "hyperparameter cannot be determined."
            ),

            wr.P(
                "The MNIST test dataset was used for validation "
                "and model selection; therefore, the reported "
                "accuracy is not an independent final test result."
            ),

            wr.P(
                "Each configuration was evaluated using a single "
                "training run. Additional experiments with "
                "different random seeds would be needed to "
                "evaluate the consistency of the results."
            ),

        ],

    )

    report.save()

    print("\nReport generated successfully!")
    print("Report URL:", report.url)


if __name__ == "__main__":
    main()