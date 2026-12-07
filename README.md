# Product Review Sentiment Analysis

This project examines whether customer reviews can be classified as positive or negative using the review text alone. Four models are compared using Amazon product reviews, with particular attention paid to how well each model identifies negative feedback.

## Dataset

The source file contains 30,846 reviews covering 21 product identifiers within one product family. Reviews with one or two stars are treated as negative, while four and five stars are treated as positive. Three-star reviews are excluded.

| Data preparation | Reviews |
| --- | ---: |
| Original records | 30,846 |
| Excluded before duplicate checks | 2,220 |
| Conflicting labels for identical text | 1,583 |
| Remaining duplicate text records | 1,815 |
| Records used for modelling | 25,228 |
| Positive reviews | 22,384 |
| Negative reviews | 2,844 |

HTML formatting is removed and URLs and email addresses are masked. Negation and punctuation are retained. The models use only the review body; ratings, customer IDs and other metadata are excluded from the input features.

## Model evaluation

The data is split by customer, with 18,921 reviews used for training and 6,307 held out for testing. Model selection uses three grouped training folds and macro F1, which gives equal weight to the two sentiment classes.

| Model | Accuracy | Macro F1 | Negative review recall |
| --- | ---: | ---: | ---: |
| Majority baseline | 88.81% | 0.470 | 0.00% |
| Multinomial naive Bayes | 90.39% | 0.606 | 15.30% |
| Balanced word logistic regression | 92.79% | 0.845 | 87.96% |
| Word and character logistic regression | 93.37% | 0.855 | 87.68% |

![Macro F1 comparison on held-out reviews](docs/results/model_comparison.jpg)

The combined word and character model had the highest mean macro F1 across the training folds. On the test set, it correctly identified 619 of 706 negative reviews. It also incorrectly flagged 331 positive reviews.

![Confusion matrix for the selected model](docs/results/confusion_matrix.jpg)

## Prioritising negative feedback

A business reviewing complaints may prefer to adjust the decision threshold rather than treat every predicted negative review as a priority. The threshold of 0.675 was selected using predictions from the training folds, before testing on the held-out customers.

| Measure | Default threshold | Training-selected threshold |
| --- | ---: | ---: |
| Negative reviews found | 619 | 554 |
| Negative reviews missed | 87 | 152 |
| Positive reviews flagged | 331 | 174 |
| Reviews flagged for follow-up | 950 | 728 |
| Negative review precision | 65.16% | 76.10% |
| Negative review recall | 87.68% | 78.47% |
| Macro F1 | 0.855 | 0.872 |

The higher threshold reduces the review workload by 222 records, at the cost of missing another 65 negative reviews. The preferred threshold would depend on the cost of missing a complaint and the available capacity for manual review.

![Precision and recall for negative reviews](docs/results/negative_precision_recall.jpg)

Review length also matters. At the selected threshold, negative review recall is 52.48% for reviews containing 1 to 10 words, compared with 95.15% for reviews over 100 words. Short complaints are therefore an important area for further evaluation.

## Run the analysis

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest -v test_sentiment
python sentiment.py
```

The scripts write aggregate metrics and charts to `results/`. The results do not contain individual review text, customer identifiers or learned vocabulary.

## Scope

Star ratings are used as sentiment labels, rather than independent human annotations. The experiment covers one product family, so the results describe performance on held-out customers within that family. They do not establish performance on new product families or future reviews. The original file's upstream redistribution terms have not been verified.

[Recorded evaluation and tests](https://github.com/LeonardLeo/Product-Review-Sentiment-Analysis/actions/runs/47883844844)
