# IMDB Sentiment Tuning

A small neural network trained on the IMDB movie review dataset, where I change
one setting at a time to see how it affects training. The aim is not the best
accuracy, it is to see what each setting actually does.

## Dataset

IMDB reviews from Keras (`tf.keras.datasets.imdb`).
25,000 reviews for training and 25,000 for testing, labelled positive or negative.
I keep the 10,000 most common words and turn each review into a 0/1 vector.

## Base model

| Layer  | Units | Activation |
|--------|-------|------------|
| Input  | 10000 | -          |
| Dense  | 16    | ReLU       |
| Dense  | 16    | ReLU       |
| Output | 1     | Sigmoid    |

Adam, binary cross-entropy, batch size 512, 10 epochs, seed 42.

## What I test

| Setting        | Values                    |
|----------------|---------------------------|
| Initialization | Glorot (Xavier), He       |
| Optimizer      | SGD, Adam, RMSprop        |
| Loss           | Binary cross-entropy, MSE |
| Activation     | ReLU, Sigmoid, Tanh       |
| Learning rate  | 0.1, 0.01, 0.001          |
| Depth          | 1 hidden layer vs 3       |

Everything else stays the same in each run.

## Results

Work in progress. Tables and plots will go in the `results/` folder.

## Run it

    pip install -r requirements.txt
    jupyter notebook imdb_sentiment_tuning.ipynb

Also runs on Colab or Kaggle as is.
