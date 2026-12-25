# McDonald's Review Rating Prediction

Predicting the star rating (1–5) of McDonald's store reviews from review text and store metadata.
Built for a Kaggle in-class competition in the Machine Learning Practice course (IIT Madras BS Degree), evaluated on accuracy.

**Final leaderboard accuracy: 0.7457**, from fine-tuned RoBERTa-large models blended with TF-IDF logistic regression and a duplicate-aware lookup.

## Problem

| | |
|---|---|
| Task | 5-class classification (rating 1–5) |
| Data | 26,500 training reviews, 7,000 test reviews, about 40 US stores |
| Features | review text, store address, coordinates, store rating count, relative review time ("4 years ago") |
| Metric | Accuracy |

The data isn't included in this repo, in line with the competition rules.

## Approach

### 1. Data cleaning
- **Types:** parsed `rating_count` ("5,468" → 5468.0) and `review_time` ("4 years ago" → 4.0 years). Dropped `store_name` and `category`, which are constant.
- **Text:** replaced corrupted emoji bytes (`ï¿½`) with a marker token, so the model still sees that an emoji was there.
- **Missing values:** all 524 missing coordinates belong to one store with a garbled address (2476 Kalākaua Ave, Honolulu), so they were imputed with that store's location.
- **Duplicates:** about 3,300 exact duplicate rows were removed from the training split *after* the train/validation split, so duplicates can't leak into validation.
- **Outliers:** detected with the IQR rule and kept. Long reviews are genuine (mostly detailed complaints), so they were handled with log transforms and sublinear TF-IDF instead.

### 2. EDA highlights
- Ratings are bimodal: 5 stars 31%, 1 star 28%, 2 stars only 9%.
- Unhappy reviewers write more: the median 1-star review is 143 characters, the median 5-star review 32.
- Average rating varies by store, from about 1.95 to 3.7.
- Most errors fall between neighbouring classes (4 vs 5, 1 vs 2); 2 stars is the hardest class.

### 3. Features
- Word TF-IDF (1–2 grams) and character TF-IDF (`char_wb`, 2–5 grams)
- One-hot encoding of store and review time
- Standardised numeric features: review age, store rating count, log length, word count, exclamation count, capital-letter ratio
- 200-dimensional TruncatedSVD of the text, for tree-based and KNN models

### 4. Models (validation accuracy, 20% stratified holdout)

| Model | Val. accuracy |
|---|---|
| RoBERTa-large (fine-tuned, 3 epochs) | **0.720** |
| LightGBM (SVD + meta features) | 0.713 |
| Ridge Classifier | 0.706 |
| Linear SVC (tuned, C=0.3) | 0.706 |
| Logistic Regression (tuned, C=3) | 0.705 |
| SGD (modified Huber) | 0.700 |
| Random Forest (SVD) | 0.686 |
| KNN (cosine, SVD) | 0.679 |
| Complement Naive Bayes (tuned, α=0.1) | 0.676 |

Hyperparameters for Logistic Regression, Linear SVC and Complement NB were tuned with 3-fold stratified grid search.

### 5. Final pipeline
1. **Blend:** RoBERTa-large probabilities combined with tuned Logistic Regression probabilities, with the weight chosen on validation.
2. **Seed ensemble:** additional RoBERTa-large models trained on 100% of the deduplicated data with different seeds, averaged into the test predictions.
3. **Duplicate lookup:** about 26% of test rows exactly match a training row on review, store and review time. For those rows the training label is used, which was about 98% accurate on validation.

| Submission | Leaderboard accuracy |
|---|---|
| Classical models + lookup | about 0.69 (validation estimate) |
| + RoBERTa-large blend | 0.7418 |
| + RoBERTa trained on full data (2-model average) | 0.7441 |
| + third RoBERTa seed | **0.7457** |

## Repository structure
```
notebooks/
  01_eda_models_roberta.ipynb   # EDA, cleaning, 9 models, tuning, comparison, final blend
  02_seed_ensemble.ipynb        # extra RoBERTa-large seed combined with the previous predictions
requirements.txt
```

## Running it
1. Join the competition on Kaggle and attach its data to a notebook.
2. Set the accelerator to GPU (T4 or P100) and turn Internet on, so the pretrained model can be downloaded.
3. Run `01_eda_models_roberta.ipynb` (about 80 minutes). It writes `submission.csv`.

## What I'd try next
- 5-fold cross-validation, so every model trains on all the data and test predictions are averaged over folds
- Other pretrained encoders (DeBERTa-v3-large, ModernBERT-large) for a more diverse ensemble
- An ordinal-aware loss, since the classes are ordered and most errors are between neighbouring ratings

## Tech stack
Python, pandas, scikit-learn, LightGBM, PyTorch, Hugging Face Transformers, matplotlib, seaborn
