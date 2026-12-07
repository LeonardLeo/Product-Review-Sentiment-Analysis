# Product Review Sentiment Analysis

Can review text identify dissatisfied customers without relying on their star rating at prediction time? This project compares four text classifiers and examines how their decisions would affect a customer service team's review workload.

The analysis uses 30,846 reviews from the supplied dataset. After removing neutral ratings, blank reviews and duplicated or conflicting texts, 25,228 reviews remain. Entire customer groups are held out from training.

## Results

The word and character TF-IDF logistic regression model led the training cross-validation comparison. On 6,307 held-out reviews, it achieved 93.37% accuracy and a macro F1 of 0.855.

| Model | Held-out macro F1 |
| --- | ---: |
| Majority baseline | 0.470 |
| Multinomial naive Bayes | 0.606 |
| Balanced word logistic regression | 0.845 |
| Word and character logistic regression | 0.855 |

Accuracy alone is insufficient here: the majority baseline achieves 88.81% accuracy without detecting a single negative review.

### Complaint prioritisation

At the default threshold, the selected model detects 619 of 706 negative reviews and flags 331 positive reviews. A threshold of 0.675, selected using training-only out-of-fold predictions, reduces the number of flagged reviews from 950 to 728. It detects 554 negative reviews instead of 619.

| Metric | Default | Training-selected |
| --- | ---: | ---: |
| Negative precision | 65.16% | 76.10% |
| Negative recall | 87.68% | 78.47% |
| Share of reviews flagged | 15.06% | 11.54% |
| Macro F1 | 0.855 | 0.872 |

At the training-selected threshold, recall is 52.5% for reviews of up to ten words and 95.2% for reviews longer than 100 words. Review length is therefore an important diagnostic when considering manual review safeguards; the comparison does not establish a causal effect.

## Run the analysis

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest -v test_sentiment
python sentiment.py
python sentiment_report.py
```

Open `results/report.html` in a browser. The report works offline and offers model comparisons, an interactive threshold explorer, review-length diagnostics and customer-bootstrap confidence intervals. The threshold explorer describes held-out results; it does not select a production operating threshold or classify new text.

The analysis also produces five figures and an aggregate metrics JSON file in `results/`. The [completed evaluation workflow](https://github.com/LeonardLeo/Product-Review-Sentiment-Analysis/actions/runs/47886854872) provides the recorded test and analysis output.

## Data and methodology

The original `Amazon Product Review.txt` is a comma-delimited review table. One- and two-star reviews define negative labels; four- and five-star reviews define positive labels. Three-star reviews are excluded. Only review text is used as model input. Ratings define labels and customer identifiers define the split; existing sentiment fields and product metadata are not model features.

Normalisation decodes HTML entities, removes common formatting tags, masks URLs and email addresses, and preserves negation and punctuation. Conflicting-label duplicate texts are removed, and one instance of each remaining normalised text is retained.

The four candidate models are compared with macro F1 in three training-only customer-group folds. TF-IDF is fitted within each fold. The held-out partition is used for reporting, not model or threshold selection. Confidence intervals use 1,000 bootstrap samples of held-out customer groups and describe uncertainty conditional on the fitted model.

## Limitations

Star ratings are imperfect proxies for sentiment. The supplied data covers one product family, so customer-disjoint results do not establish performance on unrelated products or future reviews. Scores from the class-weighted model are not calibrated probabilities. The upstream source and redistribution terms of the supplied file have not been verified. Generated reports contain aggregate counts and metrics rather than individual reviews, customer identifiers or learned vocabulary.
