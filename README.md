# IMDB Sentiment Tuning

A small neural network trained on the IMDB movie review dataset, where I change
one setting at a time to see how it affects training. The aim is not the best
accuracy, it is to see what each setting actually does.

## Dataset

IMDB reviews from Keras (`keras.datasets.imdb`).
25,000 reviews for training and 25,000 for testing, labelled positive or negative,
half of each. I keep the 10,000 most common words and turn each review into a
0/1 vector (1 = the word is in the review).

## Project layout

```
src/
  data.py       load the reviews, decode them, turn them into 0/1 vectors
  eda.py        label balance, review lengths, sample reviews, telling words
  model.py      build_model() and train_model(), used by every experiment
  results.py    collect, save and plot the results of each run

01_pipeline_and_eda.ipynb          full process once with the base settings
02_init_and_optimizer.ipynb        Xavier vs He, SGD vs Adam vs RMSprop
03_loss_and_activation.ipynb       BCE vs MSE, ReLU vs Sigmoid vs Tanh
04_learning_rate_and_depth.ipynb   0.1 / 0.01 / 0.001, 1 vs 3 hidden layers
05_summary.ipynb                   all results in one table
06_best_settings_combined.ipynb    the best setting of each experiment in one model

results/        plots and CSV files saved by the notebooks
```

## Base model

| Layer  | Units | Activation |
|--------|-------|------------|
| Input  | 10000 | -          |
| Dense  | 16    | ReLU       |
| Dense  | 16    | ReLU       |
| Output | 1     | Sigmoid    |

Glorot (Xavier) init, Adam, binary cross-entropy, batch size 512, 10 epochs,
20% of the training data for validation, seed 42. 160,305 parameters.

## Results

Validation accuracy after 10 epochs, and the epoch where validation loss was lowest.

| Setting        | Values tested             | Val accuracy             | Best epoch   |
|----------------|---------------------------|--------------------------|--------------|
| Initialization | Glorot, He                | 87.78%, 87.88%           | 3, 2         |
| Optimizer      | SGD, Adam, RMSprop        | 80.70%, 87.78%, 87.78%   | 10, 3, 3     |
| Loss           | Binary cross-entropy, MSE | 87.78%, 88.08%           | 3, 3         |
| Activation     | ReLU, Sigmoid, Tanh       | 87.78%, 89.28%, 87.54%   | 3, 10, 2     |
| Learning rate  | 0.1, 0.01, 0.001 (RMSprop)| 87.62%, 87.68%, 87.78%   | 2, 3, 3      |
| Depth          | 1 vs 3 hidden layers      | 88.38%, 87.64%           | 5, 2         |

What I noticed:
- Overfitting is the biggest effect. Most runs are at their best around epoch 2 or 3.
- Sigmoid and the 1 layer model look best at epoch 10 mainly because they learn
  slower and haven't overfit yet.
- Plain SGD is too slow for 10 epochs.
- Weight init and loss function made very little difference for a network this small.

## Best settings combined

Notebook 06 puts the winner of each experiment into one model: Glorot init, RMSprop,
learning rate 0.001, sigmoid hidden activation, 1 hidden layer (MSE and BCE both tried).

| Model                      | Test accuracy (10 epochs) | Test accuracy (early stopping) | Best epoch (early stopping) |
|----------------------------|---------------------------|--------------------------------|-----------------------------|
| Base model                 | 86.52%                    | 87.22%                         | 3                           |
| Sigmoid only               | 88.38%                    | 88.38%                         | 10                          |
| All best, MSE              | 87.71%                    | 88.34%                         | 29                          |
| All best, BCE              | 88.24%                    | 88.55%                         | 18                          |

- With the fixed 10 epochs the combined model is worse than sigmoid alone. All the winning
  settings slow learning down, and together they slow it down too much, so it underfits.
- With early stopping (up to 50 epochs, patience 3) it becomes the best model, but it needs 18 epochs.
- The best settings don't simply add up: the number of epochs is part of every result.

## Run it

    pip install -r requirements.txt
    jupyter notebook

Open the notebooks from the repo folder (they import from `src/`) and run them in
order, 01 to 06. Every run takes a few seconds on a laptop CPU.
