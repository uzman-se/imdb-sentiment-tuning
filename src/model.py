"""Build and train the ANN. Every experiment uses these two functions."""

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
