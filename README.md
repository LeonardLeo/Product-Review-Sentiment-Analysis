# Product Review Sentiment Analysis

A text-classification investigation of product reviews, using star ratings as a proxy for positive and negative sentiment. It tests whether text classifiers trained on one set of product groups generalise to reviews of different products.

## Data and methodology

The original `Amazon Product Review.txt` is a comma-delimited review table. The maintained pipeline reads only review body, star rating and product parent identifier. One- and two-star ratings define negative labels; four and five define positive labels. Three-star reviews are excluded from this binary experiment, not reclassified. The source's existing sentiment field, product names, rating values and all other metadata are excluded from model inputs.

Text normalisation preserves negation and punctuation, masks email addresses and URLs, removes conflicting-label duplicate texts, and retains one instance of each remaining normalised text. The split holds out entire product-parent groups. The majority baseline, multinomial naive Bayes and class-weighted logistic regression are compared using three training-only group folds and macro F1. TF-IDF is fitted within each fold. All selected and comparison models are evaluated on the same product-disjoint partition.

## Run

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest -v test_sentiment
python sentiment.py
```

The outputs contain aggregate counts, class-level metrics and two evaluation charts. No individual review, customer identifier, product identifier or learned vocabulary is exported by the maintained workflow.

## Limitations

Ratings are imperfect proxies for the meaning of a review. Performance on unseen product groups in this corpus does not establish generalisation to later periods, other product categories or independent human-labelled sentiment. A customer may appear in more than one product group; the split does not establish customer independence. The upstream source and redistribution terms of the supplied file have not been verified. The existing raw file remains in place; no additional raw records are distributed.
