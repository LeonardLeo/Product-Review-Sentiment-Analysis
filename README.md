# Product Review Sentiment Analysis

I used Amazon product reviews to see how well a text classifier could pick out negative feedback. The dataset is heavily skewed towards positive reviews, so I was particularly interested in how many negative reviews the models would miss.

I compared four classifiers and built an interactive report to examine their results. The report also lets you change the classification threshold and see how many reviews would need to be investigated.

![Product review sentiment analysis](docs/screenshots/report_desktop_overview.jpg)

## Model results

Of the 30,846 reviews in the original file, 25,228 remained after cleaning and excluding three-star reviews. I held out entire customers when splitting the data, leaving 6,307 reviews for testing.

| Model | Test macro F1 |
| --- | ---: |
| Majority baseline | 0.470 |
| Multinomial naive Bayes | 0.606 |
| Balanced logistic regression (word features) | 0.845 |
| Logistic regression (word and character features) | 0.855 |

The last model achieved 93.37% accuracy. It found 619 of the 706 negative reviews in the test set. For comparison, predicting every review as positive gives 88.81% accuracy but misses all 706.

## Choosing a threshold

![Interactive threshold comparison](docs/screenshots/report_desktop_triage.jpg)

Changing the threshold from 0.5 to 0.675 reduced the number of flagged reviews from 950 to 728. There were 157 fewer false alerts, but the model also missed another 65 negative reviews.

| | Default (0.5) | Selected (0.675) |
| --- | ---: | ---: |
| Negative reviews found | 619 | 554 |
| False alerts | 331 | 174 |
| Negative reviews missed | 87 | 152 |
| Precision | 65.16% | 76.10% |
| Recall | 87.68% | 78.47% |
| Macro F1 | 0.855 | 0.872 |

The report shows precision, recall and workload as the threshold changes. It also includes 95% confidence intervals calculated from 1,000 bootstrap samples of the test customers. The 0.675 threshold was chosen using training data, not the test results.

## Does review length matter?

![Precision and recall by review length](docs/screenshots/report_desktop_cohorts.jpg)

At the selected threshold, the model identified 52.5% of negative reviews containing ten words or fewer, compared with 95.2% for reviews longer than 100 words. These groups differ in other ways besides length, so this comparison does not establish why the model performs differently.

[Methodology view](docs/screenshots/report_desktop_method.jpg)

Mobile views: [Overview](docs/screenshots/report_mobile_overview.jpg), [Threshold](docs/screenshots/report_mobile_triage.jpg), [Review length](docs/screenshots/report_mobile_cohorts.jpg), [Methodology](docs/screenshots/report_mobile_method.jpg).

## Data and model training

The source file is `Amazon Product Review.txt`, a comma-delimited table. I used one- and two-star ratings as negative labels and four- and five-star ratings as positive labels. Only the review text is passed to the classifiers.

The preprocessing removes blank text, duplicate text and duplicates with conflicting labels. It decodes HTML, masks email addresses and URLs, and retains negation and punctuation. The TF-IDF vectorisers are fitted separately within each of the three customer-group training folds. Model and threshold selection use training predictions only.

The ratings are not independently annotated sentiment labels, and the dataset covers one product family. Performance on other products has not been established. The class-weighted model scores are not calibrated probabilities. The original data provider and redistribution terms have not been confirmed.

## Run locally

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest -v test_sentiment
python sentiment.py
python sentiment_report.py
```

Open `results/report.html` in a browser. No server is required. The report contains aggregate results, not customer IDs or individual review text.

The analysis also saves the [model comparison](docs/results/model_comparison.jpg), [confusion matrix](docs/results/confusion_matrix.jpg), [precision-recall curves](docs/results/negative_precision_recall.jpg), [threshold comparison](docs/results/threshold_tradeoff.jpg) and [review-length chart](docs/results/review_length.jpg) to the results folder.

Nine tests and desktop and mobile browser checks passed in [this workflow](https://github.com/LeonardLeo/Product-Review-Sentiment-Analysis/actions/runs/47899371543).
