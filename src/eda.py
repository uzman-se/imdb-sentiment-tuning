"""Simple checks and plots to understand the IMDB reviews before training."""

import numpy as np
import matplotlib.pyplot as plt

from src.data import review_to_words


def show_basic_info(train_reviews, train_labels, test_reviews, test_labels):
    """Print how many reviews we have and how many are positive or negative."""
    print("Train reviews:", len(train_reviews))
    print("Test reviews:", len(test_reviews))
    print("Positive in train:", int(train_labels.sum()))
    print("Negative in train:", int(len(train_labels) - train_labels.sum()))
    print("Positive in test:", int(test_labels.sum()))
    print("Negative in test:", int(len(test_labels) - test_labels.sum()))


def plot_label_balance(train_labels, file_name, folder="results"):
    """Bar chart of negative vs positive reviews."""
    negative = int(len(train_labels) - train_labels.sum())
    positive = int(train_labels.sum())

    plt.figure(figsize=(5, 4))
    plt.bar(["Negative (0)", "Positive (1)"], [negative, positive], color=["tab:red", "tab:green"])
    plt.title("Train reviews per label")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(folder + "/" + file_name)
    plt.show()


def get_review_lengths(reviews):
    """Return the number of words in each review."""
    lengths = []
    for review in reviews:
        lengths.append(len(review))
    return np.array(lengths)


def show_length_stats(reviews):
    """Print the shortest, longest, average and middle review length."""
    lengths = get_review_lengths(reviews)
    print("Shortest review:", lengths.min(), "words")
    print("Longest review:", lengths.max(), "words")
    print("Average review:", round(lengths.mean(), 1), "words")
    print("Median review:", int(np.median(lengths)), "words")


def plot_review_lengths(reviews, file_name, folder="results"):
    """Histogram of review lengths."""
    lengths = get_review_lengths(reviews)

    plt.figure(figsize=(7, 4))
    plt.hist(lengths, bins=50, range=(0, 1000))
    plt.axvline(lengths.mean(), color="red", linestyle="--", label="average")
    plt.title("How long are the reviews?")
    plt.xlabel("Number of words")
    plt.ylabel("Number of reviews")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder + "/" + file_name)
    plt.show()


def show_sample_reviews(reviews, labels, id_to_word, review_numbers, words_to_show=40):
    """Print a few reviews as words with their label."""
    for review_number in review_numbers:
        if labels[review_number] == 1:
            label_name = "positive"
        else:
            label_name = "negative"
        print("Review", review_number, "| label:", labels[review_number], "(" + label_name + ")")
        print(review_to_words(reviews[review_number][:words_to_show], id_to_word))
        print()


def count_words_per_label(reviews, labels):
    """Count how many times each word ID appears in positive and in negative reviews."""
    positive_counts = {}
    negative_counts = {}
    for review_number in range(len(reviews)):
        for word_id in reviews[review_number]:
            if labels[review_number] == 1:
                positive_counts[word_id] = positive_counts.get(word_id, 0) + 1
            else:
                negative_counts[word_id] = negative_counts.get(word_id, 0) + 1
    return positive_counts, negative_counts


def get_telling_words(reviews, labels, id_to_word, how_many=15, min_count=1000):
    """Words that appear much more in one kind of review than the other.

    For each word: ratio = times in positive reviews / times in negative reviews.
    High ratio = a "positive" word, low ratio = a "negative" word.
    Rare words (less than min_count times) are skipped, and so are
    the special marks (word IDs 0 to 3).
    """
    positive_counts, negative_counts = count_words_per_label(reviews, labels)

    ratios = {}
    for word_id in positive_counts:
        if word_id < 4:
            continue
        positive = positive_counts.get(word_id, 0)
        negative = negative_counts.get(word_id, 0)
        if positive + negative < min_count:
            continue
        ratios[word_id] = (positive + 1) / (negative + 1)

    sorted_ids = sorted(ratios, key=ratios.get, reverse=True)

    positive_words = []
    for word_id in sorted_ids[:how_many]:
        positive_words.append((id_to_word.get(word_id, "?"), round(ratios[word_id], 2)))

    negative_words = []
    for word_id in sorted_ids[-how_many:][::-1]:
        negative_words.append((id_to_word.get(word_id, "?"), round(1 / ratios[word_id], 2)))

    return positive_words, negative_words


def plot_telling_words(positive_words, negative_words, file_name, folder="results"):
    """Two bar charts: words that point to positive and words that point to negative."""
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    words = [pair[0] for pair in positive_words]
    ratios = [pair[1] for pair in positive_words]
    plt.barh(words, ratios, color="tab:green")
    plt.gca().invert_yaxis()
    plt.title("Words that point to POSITIVE")
    plt.xlabel("Times more in positive than negative reviews")

    plt.subplot(1, 2, 2)
    words = [pair[0] for pair in negative_words]
    ratios = [pair[1] for pair in negative_words]
    plt.barh(words, ratios, color="tab:red")
    plt.gca().invert_yaxis()
    plt.title("Words that point to NEGATIVE")
    plt.xlabel("Times more in negative than positive reviews")

    plt.tight_layout()
    plt.savefig(folder + "/" + file_name)
    plt.show()
