# Pizza Review Sentiment Analysis

A multilingual sentiment classification project that predicts negative, neutral or positive sentiment from customer pizza reviews. It compares recurrent neural networks with a text-based machine learning benchmark and evaluates the selected model on unseen reviews.

**Technologies:** Python, TensorFlow, Keras, scikit-learn, SciPy, NumPy, pandas, Matplotlib, Seaborn, deep-translator

**Academic module:** Deep Learning — Singapore Polytechnic

## Approach

- Explore score distributions and use density estimation to support the three sentiment categories.
- Clean invalid records, remove duplicate and conflicting reviews, examine language and text-length distributions, and tokenise reviews into padded sequences.
- Create a stratified 80/10/10 split before applying English–Malay back translation to the training data only.
- Compare SimpleRNN, LSTM and GRU architectures, including dropout, embedding size, recurrent units and class-weight experiments.
- Benchmark against TF-IDF with logistic regression, and select the final Keras model using validation macro F1.

## Results

The selected SimpleRNN model uses a 64-dimensional embedding, a 64-unit recurrent layer and a tuned spatial dropout rate of 0.15.

| Metric | Recorded value |
| --- | ---: |
| Validation accuracy | 93.42% |
| Validation macro F1 | 0.9304 |
| Test accuracy | 90.91% |
| Test macro F1 | 0.9046 |

The TF-IDF logistic regression benchmark reached validation macro F1 of 0.9014. The selected model was evaluated on 77 held-out reviews. These are results recorded in the notebook, not a fresh evaluation.

## Repository structure

- [pizza-review-sentiment-analysis.ipynb](pizza-review-sentiment-analysis.ipynb) — data exploration, augmentation, training and evaluation.
- [best_partB_rnn.weights.h5](best_partB_rnn.weights.h5) — saved weights for the selected RNN.

## Getting started

Use a Python 3.10 environment (the notebook records Python 3.10.0).

```bash
python -m pip install jupyter tensorflow scikit-learn scipy numpy pandas matplotlib seaborn deep-translator visualkeras
```

The original coursework dataset is not included. Place a compatible CSV with `Review`, `Score` and `Language` columns at `datasets/pizza-reviews.csv`, then run the notebook in order.

```bash
jupyter notebook pizza-review-sentiment-analysis.ipynb
```

Training-only back translation uses Google Translate through deep-translator and requires an internet connection; the notebook provides a flag to disable it. Disabling augmentation can change the results. The saved weights require the matching network architecture, fitted tokenisation and preprocessing.
