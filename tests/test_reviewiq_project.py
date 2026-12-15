"""Integration tests against the student's own artifacts; missing files fail."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score
from src.sentiment import load_sentiment_model, analyze_reviews
from src.insights import summarize_feedback
from src.category_rules import CATEGORY_ORDER

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'Positive','Negative','Neutral'}

@pytest.fixture(scope='module')
def splits():
    p = ROOT/'data'/'processed'
    return tuple(pd.read_csv(p/name) for name in ['train_reviews.csv','test_reviews.csv'])

@pytest.fixture(scope='module')
def actual_model():
    return load_sentiment_model()

def test_dataset_integrity(splits):
    train,test = splits
    assert len(train)+len(test) >= 3000
    def keys(df):
        assert df.Text.notna().all() and df.Sentiment.notna().all()
        assert set(df.Sentiment) == LABELS
        assert df.Score.isin([1,2,3,4,5]).all()
        assert df.Score.map({1:'Negative',2:'Negative',3:'Neutral',4:'Positive',5:'Positive'}).equals(df.Sentiment)
        normalized = df.Text.str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
        assert normalized.ne('').all() and not normalized.duplicated().any()
        return set(normalized)
    assert not keys(train).intersection(keys(test))

def test_real_model_metadata(actual_model,splits):
    meta = json.loads((ROOT/'models'/'model_metadata.json').read_text(encoding='utf-8'))
    assert set(actual_model.classes_) == LABELS
    assert meta['training_records'] == len(splits[0])
    assert meta['classifier'] == type(actual_model.named_steps['classifier']).__name__
    assert meta['vocabulary_size'] == len(actual_model.named_steps['tfidf'].vocabulary_)

def test_real_model_inference(actual_model,splits):
    texts = splits[1].Text.head(20).tolist()
    out = analyze_reviews(texts,actual_model,batch_size=7)
    assert len(out) == len(texts)
    assert out.Review.tolist() == texts
    assert out.Status.eq('Analyzed').all()
    assert out.Sentiment.tolist() == actual_model.predict(texts).tolist()
    assert out.Primary_Category.isin(CATEGORY_ORDER).all()
    assert np.isfinite(out.Sentiment_Score.astype(float)).all()
    assert summarize_feedback(out)['matrix'].to_numpy().sum() == len(texts)

def test_saved_evaluation_reproduces(actual_model,splits):
    report = json.loads((ROOT/'reports'/'evaluation'/'evaluation_summary.json').read_text(encoding='utf-8'))
    train,test = splits
    assert report['training_records'] == len(train)
    assert report['testing_records'] == len(test)
    pred = actual_model.predict(test.Text)
    assert report['accuracy'] == pytest.approx(accuracy_score(test.Sentiment,pred),abs=1e-6)
    assert report['macro_f1'] == pytest.approx(f1_score(test.Sentiment,pred,average='macro'),abs=1e-6)
    assert report['correct_predictions'] == int((pred == test.Sentiment.to_numpy()).sum())
    assert report['correct_predictions']+report['incorrect_predictions'] == len(test)

def test_category_annotation_format():
    df = pd.read_csv(ROOT/'data'/'processed'/'category_validation.csv',keep_default_na=False)
    assert len(df) >= 60
    assert df.Text.str.strip().ne('').all()
    for primary, multi in zip(df.Expected_Category,df.Expected_Categories):
        labels = {x.strip() for x in multi.split('|') if x.strip()}
        assert primary.strip() in CATEGORY_ORDER
        assert primary.strip() in labels
        assert labels.issubset(CATEGORY_ORDER)
        assert 'Other' not in labels or len(labels)==1
