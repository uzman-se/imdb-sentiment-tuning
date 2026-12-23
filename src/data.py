"""Load the IMDB reviews and turn them into numbers the model can read."""

import numpy as np
import keras

NUMBER_OF_WORDS = 10000


def load_reviews(number_of_words=NUMBER_OF_WORDS):
    """Download IMDB and keep only the most common words."""
    (train_reviews, train_labels), (test_reviews, test_labels) = keras.datasets.imdb.load_data(
        num_words=number_of_words
    )
    return train_reviews, train_labels, test_reviews, test_labels


def get_id_to_word():
    """Make a lookup from word ID to word.

    Inside the reviews every word ID is moved up by 3,
    because 0, 1 and 2 are kept for padding, start and unknown word.
    """
    word_to_id = keras.datasets.imdb.get_word_index()
    id_to_word = {}
    for word, word_id in word_to_id.items():
        id_to_word[word_id + 3] = word
    return id_to_word


def review_to_words(review, id_to_word):
    """Turn a list of word IDs back into a sentence."""
    words = []
    for word_id in review:
        words.append(id_to_word.get(word_id, "?"))
    return " ".join(words)


def reviews_to_vectors(reviews, number_of_words=NUMBER_OF_WORDS):
    """Turn each review into a row of 0s and 1s (1 = the word is in the review)."""
    vectors = np.zeros((len(reviews), number_of_words), dtype="float32")
    for review_number in range(len(reviews)):
        for word_id in reviews[review_number]:
            vectors[review_number, word_id] = 1
    return vectors


def prepare_data(number_of_words=NUMBER_OF_WORDS):
    """Load the reviews and return them ready for the model."""
    train_reviews, train_labels, test_reviews, test_labels = load_reviews(number_of_words)
    x_train = reviews_to_vectors(train_reviews, number_of_words)
    x_test = reviews_to_vectors(test_reviews, number_of_words)
    y_train = train_labels
    y_test = test_labels
    return x_train, y_train, x_test, y_test
