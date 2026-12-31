# AI-Based Network Intrusion Detection

I built a machine learning system that classifies network connections as normal traffic or attack traffic, using the NSL-KDD dataset from the Canadian Institute for Cybersecurity, University of New Brunswick.

## What I did

- Loaded KDDTrain+ (125,973 connections) for training and KDDTest+ (22,544 connections) for evaluation. The official test split contains attack types that do not appear in training, so it measures generalisation to unseen attacks rather than memorisation.
- Converted the attack labels to a binary target: normal (0) or attack (1).
- Preprocessed the 41 connection features with one-hot encoding for protocol, service and flag, and standard scaling for numeric features.
- Compared Logistic Regression with a Random Forest classifier.
- Inspected Random Forest feature importance so alerts can be explained by the connection features that drive them. The strongest features were src_bytes, dst_bytes, connection flag, same-service rate and different-service rate.

## Results

On a stratified 20% held-out split of KDDTrain+ (25,195 connections, known attack types in both training and test), the Random Forest reached **99.90% accuracy, 99.95% attack precision, 99.85% recall and 99.90% F1**. This is the evaluation most public NSL-KDD projects report, with scores around 99.7%.

The official KDDTest+ split is much harder because it contains attack types never seen in training. Results there:

| Model | Accuracy | Attack precision | Attack recall | Attack F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 75.43% | 91.77% | 62.42% | 74.31% |
| Random Forest | 77.61% | 96.89% | 62.67% | 76.11% |

The Random Forest rarely raises false alarms, with 96.89% attack precision, but recall is the honest weakness: about 37% of attacks in the test split are missed, largely because the test set contains unseen attack types. Improving recall without losing precision, for example with class weighting, threshold tuning or newer datasets such as CICIDS2017, is the natural next step.

## Run it

```bash
pip install pandas scikit-learn joblib
python intrusion_detection.py
```

The script downloads the dataset, trains both models, prints the classification reports, saves the Random Forest model as `intrusion_detection_model.joblib`, and writes `results.json`.

## Tools

Python, Pandas, scikit-learn, Joblib.
