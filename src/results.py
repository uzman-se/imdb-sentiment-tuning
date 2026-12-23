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
