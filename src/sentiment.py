"""Inference helpers for the existing ReviewIQ sentiment and category engines."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.categorization import categorize_feedback

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_COLUMNS = [
    'Row', 'Review', 'Status', 'Error', 'Sentiment', 'Sentiment_Score',
    'Score_Type', 'Score_Gap', 'Primary_Category', 'All_Categories',
    'Category_Score', 'Category_Tie', 'Matched_Evidence'
]


def load_sentiment_model():
    path = ROOT / 'models' / 'sentiment_pipeline.joblib'
    if not path.is_file():
        raise FileNotFoundError(f'Trained model not found: {path}')
    # Only deserialize your own trusted Phase 4 model.
    return joblib.load(path)


def _predict_batch(model, texts):
    labels = model.predict(texts)
    if hasattr(model, 'predict_proba'):
        values = np.asarray(model.predict_proba(texts))
        score_type = 'Predicted probability (uncalibrated)'
    elif hasattr(model, 'decision_function'):
        values = np.asarray(model.decision_function(texts))
        if values.ndim == 1:
            values = np.column_stack((-values, values))
        score_type = 'Decision score'
    else:
        return [(str(label), None, 'Unavailable', None) for label in labels]
    classes = list(model.classes_)
    sorted_values = np.sort(values, axis=1)
    gaps = sorted_values[:, -1] - sorted_values[:, -2]
    return [(str(label), float(values[i, classes.index(label)]), score_type,
             float(gaps[i])) for i, label in enumerate(labels)]


def analyze_reviews(reviews, model, batch_size=256):
    """Preserve input order; reject invalid rows and predict valid rows in batches."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    rows, valid = [], []
    for i, review in enumerate(reviews, start=1):
        row = dict.fromkeys(OUTPUT_COLUMNS)
        row.update(Row=i, Review=review, Status='Invalid', Error='')
        rows.append(row)
        try:
            if not isinstance(review, str) or not review.strip():
                raise ValueError('Review must contain non-empty text.')
            category = categorize_feedback(review)
        except (ValueError, TypeError) as exc:
            row['Error'] = str(exc)
            continue
        row.update(Status='Analyzed', Primary_Category=category['category'],
                   All_Categories=' | '.join(category['categories']),
                   Category_Score=category['category_score'],
                   Category_Tie=category['primary_tie'],
                   Matched_Evidence=json.dumps(category['matched_evidence'], ensure_ascii=False))
        valid.append((row, review))
    for start in range(0, len(valid), batch_size):
        batch = valid[start:start + batch_size]
        scores = _predict_batch(model, [review for _, review in batch])
        for (row, _), (label, score, score_type, gap) in zip(batch, scores):
            row.update(Sentiment=label, Sentiment_Score=score,
                       Score_Type=score_type, Score_Gap=gap)
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def analyze_feedback(review, model):
    result = analyze_reviews([review], model).iloc[0].to_dict()
    if result['Status'] != 'Analyzed':
        raise ValueError(result['Error'])
    return result
