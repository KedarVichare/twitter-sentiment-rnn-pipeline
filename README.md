# Twitter Sentiment RNN Pipeline

Twitter sentiment classification using multiple embedding approaches and RNN architectures.

## Setup

```bash
pip install pandas numpy scikit-learn tensorflow keras gensim
```

## Dataset

Sentiment140 (Twitter sentiment corpus)
- Download: [Sentiment140](http://help.sentiment140.com/for-students)
- Training: 180,000 tweets
- Validation: 4,000 tweets
- Test: 4,000 tweets

Place `training.1600000.processed.noemoticon.csv` in project root.

## Run

```bash
jupyter notebook problem1_sentiment_classification.ipynb
```

## Models Compared

| Model | Embedding | Architecture | Performance |
|-------|-----------|--------------|-------------|
| TF-IDF | TF-IDF (5k features) | Dense/CNN | Baseline |
| Word2Vec | Word2Vec (100d) | LSTM/GRU/BiLSTM | - |
| GloVe | GloVe (50d) | LSTM/GRU/BiLSTM | - |

## Key Components

- Text preprocessing: URL removal, mention removal, punctuation handling
- Tokenization: 40k vocab, 60 max length
- Error analysis: 50 misclassified tweets categorized (sarcasm, negation, etc.)
