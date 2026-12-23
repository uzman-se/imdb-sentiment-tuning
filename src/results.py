"""Collect, save and plot the results of each run."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_results(experiment, setting, model, history, x_test, y_test):
    """Print and return the final numbers of one run."""
    train_loss = history.history["loss"][-1]
    val_loss = history.history["val_loss"][-1]
    val_accuracy = history.history["val_accuracy"][-1]
    lowest_val_loss = min(history.history["val_loss"])
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    print(setting, "| train loss:", round(train_loss, 4), "| val loss:", round(val_loss, 4),
          "| val accuracy:", round(val_accuracy, 4), "| best epoch:", best_epoch,
          "| test accuracy:", round(test_accuracy, 4))

    return {
        "experiment": experiment,
        "setting": setting,
        "train_loss": round(train_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_accuracy": round(val_accuracy, 4),
        "lowest_val_loss": round(lowest_val_loss, 4),
        "best_epoch": best_epoch,
        "test_accuracy": round(test_accuracy, 4),
    }


def plot_results(histories, title, file_name, folder="results"):
    """Two graphs per experiment: validation loss and validation accuracy for every epoch."""
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    for setting, history in histories.items():
        epochs = range(1, len(history.history["val_loss"]) + 1)
        plt.plot(epochs, history.history["val_loss"], marker="o", label=setting)
    plt.title(title + ": validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    for setting, history in histories.items():
        epochs = range(1, len(history.history["val_accuracy"]) + 1)
        plt.plot(epochs, history.history["val_accuracy"], marker="o", label=setting)
    plt.title(title + ": validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(folder + "/" + file_name)
    plt.show()


def save_table(results_list, file_name, folder="results"):
    """Save a list of results as a CSV file and return it as a table."""
    table = pd.DataFrame(results_list)
    table.to_csv(folder + "/" + file_name, index=False)
    return table


def save_histories(histories, experiment, file_name, folder="results"):
    """Save the numbers of every epoch of every run as a CSV file."""
    rows = []
    for setting, history in histories.items():
        for epoch in range(len(history.history["loss"])):
            rows.append({
                "experiment": experiment,
                "setting": setting,
                "epoch": epoch + 1,
                "train_loss": round(history.history["loss"][epoch], 4),
                "train_accuracy": round(history.history["accuracy"][epoch], 4),
                "val_loss": round(history.history["val_loss"][epoch], 4),
                "val_accuracy": round(history.history["val_accuracy"][epoch], 4),
            })
    table = pd.DataFrame(rows)
    table.to_csv(folder + "/" + file_name, index=False)
    return table


def plot_train_vs_val(history, title, file_name, folder="results"):
    """Train vs validation loss and accuracy of one run (shows overfitting)."""
    epochs = range(1, len(history.history["loss"]) + 1)
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.history["loss"], marker="o", label="train")
    plt.plot(epochs, history.history["val_loss"], marker="o", label="validation")
    plt.title(title + ": loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.history["accuracy"], marker="o", label="train")
    plt.plot(epochs, history.history["val_accuracy"], marker="o", label="validation")
    plt.title(title + ": accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(folder + "/" + file_name)
    plt.show()


def show_confusion_matrix(model, x_test, y_test, file_name, folder="results"):
    """Count right and wrong predictions on the test set (threshold 0.5)."""
    probabilities = model.predict(x_test, verbose=0).ravel()
    predictions = (probabilities > 0.5).astype(int)

    true_negative = int(((predictions == 0) & (y_test == 0)).sum())
    false_positive = int(((predictions == 1) & (y_test == 0)).sum())
    false_negative = int(((predictions == 0) & (y_test == 1)).sum())
    true_positive = int(((predictions == 1) & (y_test == 1)).sum())
    matrix = np.array([[true_negative, false_positive], [false_negative, true_positive]])

    print("True negative:", true_negative, "| False positive:", false_positive)
    print("False negative:", false_negative, "| True positive:", true_positive)
    print("Precision:", round(true_positive / (true_positive + false_positive), 4))
    print("Recall:", round(true_positive / (true_positive + false_negative), 4))

    plt.figure(figsize=(4.5, 4))
    plt.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            plt.text(column, row, matrix[row, column], ha="center", va="center", fontsize=14)
    plt.xticks([0, 1], ["Negative", "Positive"])
    plt.yticks([0, 1], ["Negative", "Positive"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(folder + "/" + file_name)
    plt.show()
    return matrix
