"""Build, train and inspect the ANN. Every experiment uses these functions."""

import math

import numpy as np
import tensorflow as tf
import keras
from keras import layers, models

from src.data import NUMBER_OF_WORDS

SEED = 42
EPOCHS = 10
BATCH_SIZE = 512
VALIDATION_SPLIT = 0.2


def build_model(activation="relu", initializer="glorot_uniform", hidden_layers=2, neurons=16,
                number_of_words=NUMBER_OF_WORDS):
    """Make a fresh ANN.

    Base model: 10000 inputs -> 16 relu -> 16 relu -> 1 sigmoid.
    The seed is reset every time, so every model starts from the same random weights.
    """
    keras.utils.set_random_seed(SEED)
    model = models.Sequential()
    model.add(layers.Input(shape=(number_of_words,)))
    for layer_number in range(hidden_layers):
        model.add(layers.Dense(neurons, activation=activation, kernel_initializer=initializer))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


def train_model(model, x_train, y_train, optimizer="adam", loss="binary_crossentropy"):
    """Compile and train the model. The last 20% of the train data is used for validation."""
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        verbose=0,
    )
    return history


def describe_layers(model):
    """Neurons, weights, biases and parameters of every layer.

    weights = inputs x neurons, biases = neurons, parameters = weights + biases
    """
    rows = []
    layer_names = []
    for layer_number in range(len(model.layers) - 1):
        layer_names.append("Hidden " + str(layer_number + 1))
    layer_names.append("Output")

    for layer_number in range(len(model.layers)):
        layer = model.layers[layer_number]
        inputs = layer.kernel.shape[0]
        neurons = layer.units
        weights = inputs * neurons
        biases = neurons
        rows.append({
            "layer": layer_names[layer_number],
            "inputs": inputs,
            "neurons": neurons,
            "activation": layer.activation.__name__,
            "weights": weights,
            "biases": biases,
            "parameters": weights + biases,
        })
    return rows


def get_init_limits(model, initializer):
    """Starting weight range of every layer: formula limit vs the real largest weight.

    Glorot (Xavier) uniform: weights between -limit and +limit, limit = sqrt(6 / (inputs + neurons))
    He uniform:              weights between -limit and +limit, limit = sqrt(6 / inputs)
    The output layer always uses Glorot (Keras default), because build_model
    only changes the initializer of the hidden layers.
    """
    rows = []
    for layer_number in range(len(model.layers)):
        layer = model.layers[layer_number]
        inputs = layer.kernel.shape[0]
        neurons = layer.units
        layer_initializer = initializer
        if layer_number == len(model.layers) - 1:
            layer_initializer = "glorot_uniform"
        if layer_initializer == "glorot_uniform":
            limit = math.sqrt(6 / (inputs + neurons))
        else:
            limit = math.sqrt(6 / inputs)
        largest_weight = float(np.abs(layer.kernel.numpy()).max())
        rows.append({
            "layer": layer_number + 1,
            "initializer": layer_initializer,
            "inputs": inputs,
            "neurons": neurons,
            "limit_formula": round(limit, 4),
            "largest_start_weight": round(largest_weight, 4),
        })
    return rows


def get_gradient_sizes(model, x_batch, y_batch, loss="binary_crossentropy"):
    """Average size of the weight gradients (dL/dw) in each layer, before any training.

    Small numbers in the first layer mean that layer learns slowly (vanishing gradient).
    """
    loss_function = keras.losses.get(loss)
    labels = y_batch.reshape(-1, 1).astype("float32")
    with tf.GradientTape() as tape:
        predictions = model(x_batch)
        loss_value = tf.reduce_mean(loss_function(labels, predictions))
    gradients = tape.gradient(loss_value, model.trainable_weights)

    sizes = []
    for layer_number in range(len(model.layers)):
        weight_gradient = gradients[layer_number * 2]
        sizes.append(float(np.abs(weight_gradient.numpy()).mean()))
    return sizes
