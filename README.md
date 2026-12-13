# Word Embeddings and Text Classification

**Group 70 | Assignment 1 | Feedforward neural network for movie-description classification**

A feedforward neural network is trained to predict a movie's genre from its text description. At the same time it learns 10-dimensional word embeddings, which are then extracted, visualised with PCA, used to classify two unseen descriptions, and compared with cosine similarity.

## Team Members

| S.No | Name | BITS ID |
|------|------|---------|
| 1 | Pranita Shringarpure | 2025ac05297 |
| 2 | King Allwin P | 2025ac05398 |
| 3 | Neha Kumawat | 2025ad05047 |
| 4 | Jairam Palla | 2025ad05086 |
| 5 | Adesh Parab | 2022ac05392 |

## Repository Contents

| File | Description |
|------|-------------|
| `Group70_Assignment1.ipynb` | Final notebook (Parts 1 to 3, with outputs) |
| `MovieDataset.csv` | Dataset from the problem statement (place next to the notebook) |
| `screenshots/` | Created by the notebook: `predictions.png` and `cosine_similarity.png` |
| `README.md` | This file |

## Dataset

`MovieDataset.csv` has 1,000 rows and two columns:

| Column | Role |
|--------|------|
| `Overview` | Free-text movie description (input) |
| `Genre` | Category (target label) |

The notebook auto-detects these two columns. To set them manually, edit `TEXT_COL` and `LABEL_COL` in the config cell.

**Samples per genre (14 categories):**

| Genre | Samples | Genre | Samples |
|-------|--------:|-------|--------:|
| Drama | 289 | Mystery | 12 |
| Action | 172 | Horror | 11 |
| Comedy | 155 | Western | 4 |
| Crime | 107 | Film-Noir | 3 |
| Biography | 88 | Fantasy | 2 |
| Animation | 82 | Family | 2 |
| Adventure | 72 | Thriller | 1 |

The data is heavily imbalanced: Drama alone is about 29% of the samples, and six genres have 4 or fewer.

## Requirements

- Python 3 with Jupyter (the submitted run used Python 3.14.4 and TensorFlow 2.22.0)
- Libraries: `tensorflow`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn notebook
```

If TensorFlow is missing inside Jupyter, run `%pip install tensorflow` in a cell and restart the kernel.

## How to Run

1. Put `MovieDataset.csv` in the same folder as `Group70_Assignment1.ipynb`.
2. Start Jupyter with `jupyter notebook` and open the notebook.
3. Choose **Kernel > Restart & Run All**. If you run cells one at a time, run the imports cell first.
4. After the run, the `screenshots` folder next to the notebook contains the saved result images.

## Approach

### Part 1: Data preparation
1. Load the CSV and detect the text and label columns.
2. EDA: number of samples, number of categories, bar chart of samples per category, and words-per-description statistics.
3. Clean the text: lower-case, then remove punctuation, special characters and digits (regex `[^a-z\s]`).
4. Encode labels with `LabelEncoder`, then split 80/20 into train and test (800 / 200), stratified when possible, with `random_state=42`.
5. Tokenize and vectorize with a Keras `TextVectorization` layer fitted on the training split only: vocabulary of 4,868 tokens, sequences padded or truncated to `MAX_LEN = 40` (95th percentile of description length).

### Part 2: Model

| Layer | Output shape | Details |
|-------|--------------|---------|
| Input | (None, 40) | integer token ids |
| Embedding | (None, 40, 10) | 4,868 x 10, `mask_zero=True` |
| GlobalAveragePooling1D | (None, 10) | average of the word vectors, padding ignored |
| Dense x3 | (None, 100) | ReLU, each followed by Dropout(0.3) |
| Output Dense | (None, 14) | softmax |

- Total parameters: 71,394 (all trainable)
- Loss: sparse categorical cross-entropy; optimizer: Adam, learning rate 1e-3
- Training: batch size 32, up to 60 epochs, 20% of the training data held out for validation, `EarlyStopping` on validation loss (patience 5, best weights restored). Training stopped after 10 epochs.
- Evaluation: test loss and accuracy, per-class classification report and confusion matrix.

### Part 3: Embeddings, predictions and similarity
- Extract the embedding matrix from the `embedding` layer (shape 4,868 x 10) and build a word-to-vector dictionary.
- Plot the 150 most frequent words plus the words of interest in 2-D using PCA.
- Predict the genre of the two given descriptions (top-3 probabilities and out-of-vocabulary words are printed).
- Compute cosine similarity for: Brilliant / Superb, Tragedy / Popcorn, Enjoyable / Boring.
- Render the prediction results and the cosine similarity table as images and save them to `screenshots/predictions.png` and `screenshots/cosine_similarity.png`.

## Assumptions

1. The dataset has one free-text column and one categorical label column.
2. Because a feedforward network needs a fixed-size input, the embedded sequence is averaged with `GlobalAveragePooling1D`.
3. The output layer is `Dense(num_classes, softmax)` trained with sparse categorical cross-entropy.
4. Dropout (0.3) and early stopping were added to reduce over-fitting. These are changes to the suggested architecture.
5. Words that were not seen in the training split are mapped to the `[UNK]` token.

## Results from the Submitted Run

| Item | Value |
|------|-------|
| Samples / categories | 1,000 / 14 |
| Train / test split | 800 / 200 |
| Vocabulary size | 4,868 |
| Test loss | 1.9817 |
| Test accuracy | 0.3150 |
| PCA explained variance (PC1 + PC2) | 0.442 + 0.098 = 0.540 |

**Predictions for the two given descriptions**

| Description | Predicted class | Top probabilities |
|-------------|-----------------|-------------------|
| (a) Anthropomorphic animals, bunny cop and fox | Drama | Drama 0.299, Action 0.180, Comedy 0.146 |
| (b) Humanoid robot in a suburban high school | Drama | Drama 0.288, Action 0.177, Comedy 0.147 |

**Cosine similarity**

| Pair | Result |
|------|--------|
| Brilliant, Superb | not in vocabulary |
| Tragedy, Popcorn | not in vocabulary |
| Enjoyable, Boring | not in vocabulary |

## Observations and Inferences

The notebook has an Observation and Inference cell after each step. This is a summary of the main points.

- **Class imbalance and accuracy.** The test accuracy of 31.5% is almost exactly the share of Drama in the test set (63 of 200). The classification report shows the model predicting Drama for every test sample (recall 1.00 for Drama, 0.00 for all other classes). The model has therefore learned little beyond the majority class, and the accuracy figure alone is misleading on imbalanced data.
- **Small data.** With 800 training descriptions of about 25 words each and a vocabulary of 4,868 words, most words appear only a handful of times, so the embeddings have little signal to learn from.
- **Training behaviour.** Validation loss stopped improving early and training stopped at epoch 10, which suggests the network could not find a useful pattern in this data and setup.
- **PCA plot.** Two components explain 54% of the variance, so distances in the 2-D plot are only an approximation of the 10-D space.
- **Predictions.** Both descriptions were classified as Drama with low confidence (below 0.30). This follows from the model favouring the majority class, not from a judgement about the plots. Description (b) also had 6 out-of-vocabulary words (advanced, humanoid, activated, navigate, landscape, evading).
- **Cosine similarity.** Only "brilliant" and "tragedy" were found in the vocabulary (the PCA cell reports `superb`, `popcorn`, `enjoyable` and `boring` as missing), so no similarity values could be computed for any pair. The vocabulary is built from only 800 training descriptions of movie plots, so sentiment words are rare.

## Limitations and Possible Improvements

- Use class weights or oversample minority genres, or merge very small genres, to address the imbalance.
- Report macro-averaged F1 as well as accuracy.
- Build the vocabulary from all available text (not only the training split) so the words of interest are included, or add them from a pretrained embedding such as GloVe.
- Try a lower dropout rate, a different learning rate, or a larger embedding dimension if the assignment allows it.
