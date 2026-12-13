# AI Sentiment Analyzer

A beginner-friendly Natural Language Processing (NLP) project that classifies text as **positive**, **negative**, or **neutral** using a Multinomial Naive Bayes machine-learning model.

## What this project demonstrates

- Python programming
- Text preprocessing and tokenization
- Supervised machine learning
- Bag-of-words word counts
- Multinomial Naive Bayes classification
- Laplace smoothing for words not seen during training

## Requirements

- Python 3.8 or newer
- No third-party packages required (uses Python's standard library)

## Run the project

1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Train the model:

   ```bash
   python train.py
   ```

4. Start the predictor:

   ```bash
   python predict.py
   ```

5. Enter a sentence, for example: `I really love this service!`
6. Type `quit` to exit.

The training script creates `sentiment_model.json`. You can regenerate it at any time by running `python train.py` again.

## Project structure

```text
ai_sentiment_analyzer/
├── data/
│   └── sentiment_data.csv
├── train.py
├── predict.py
├── sentiment_model.json   # generated after training
└── README.md
```

## How it works

1. The training script reads labelled example sentences from the CSV file.
2. It converts each sentence into lowercase word tokens.
3. It counts how often each word appears in each sentiment category.
4. The Naive Bayes model estimates which category is most likely for new text.
5. Laplace smoothing helps the model handle words that were not present in a category's training examples.

## Important limitation

This is a small educational demonstration trained on a tiny, hand-written dataset. It is not suitable for business decisions or real-world sentiment measurement. Its predictions can be wrong, especially for sarcasm, slang, mixed feelings, and words it has not learned. A larger, more varied dataset and proper evaluation would be needed for a production model. The displayed relative score is not a calibrated probability.

## Example

```text
Your text: I love this product
Prediction: POSITIVE
```

## Author

Created as a beginner machine-learning portfolio project. Add your name and GitHub profile here before publishing.
