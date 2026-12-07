# Product Review Sentiment Analysis

A text-classification investigation of product reviews, using star ratings as a proxy for positive and negative sentiment. It evaluates text classification on customers excluded from training within the supplied product family.

## Data and methodology

The original `Amazon Product Review.txt` is a comma-delimited review table. The maintained pipeline reads review body, star rating and customer identifier for grouping, plus product identifiers for aggregate source coverage. One- and two-star ratings define negative labels; four and five define positive labels. Three-star reviews are excluded from this binary experiment, not reclassified. The source's existing sentiment field, product names, rating values and all other metadata are excluded from model inputs.

Text normalisation decodes HTML entities and common formatting tags, preserves negation and punctuation, masks email addresses and URLs, removes conflicting-label duplicate texts, and retains one instance of each remaining normalised text. The split holds out entire customer groups. The majority baseline, multinomial naive Bayes, class-weighted word-based logistic regression and combined word/character logistic regression are compared using three training-only group folds and macro F1. TF-IDF is fitted within each fold. All selected and comparison models are evaluated on the same customer-disjoint partition. A separate threshold diagnostic uses only out-of-fold training predictions to choose a negative-review decision threshold; the held-out labels are never used to choose it. Precision–recall curves show the trade-off between recovering negative reviews and sending positive reviews for unnecessary follow-up.

## Run

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest -v test_sentiment
python sentiment.py
```

The outputs contain aggregate counts, class-level metrics and evaluation charts. No individual review, customer identifier, product identifier or learned vocabulary is exported by the maintained workflow.

## Limitations

Ratings are imperfect proxies for the meaning of a review. The eligible records contain only one product-parent group, making a product-disjoint experiment impossible. A customer-disjoint split avoids reusing customer IDs across training and testing, but does not establish performance on unseen products, later periods, or independent human-labelled sentiment. The upstream source and redistribution terms of the supplied file have not been verified. The existing raw file remains in place; no additional raw records are distributed.
