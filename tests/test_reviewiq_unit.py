"""Deterministic software checks; not a measurement of ML accuracy."""
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from src.preprocessing import normalize_review
from src.feature_engineering import build_vectorizer
from src.categorization import categorize_feedback
from src.category_rules import CATEGORY_ORDER
from src.sentiment import analyze_reviews, analyze_feedback, OUTPUT_COLUMNS
from src.insights import summarize_feedback, recommend_actions

@pytest.mark.parametrize('raw,expected', [
    ('GOOD Product','good product'), ('I can\'t recommend it.','i can not recommend it.'),
    ("This isn't good.",'this is not good.'), ("I won’t buy it.",'i will not buy it.'),
    ('good<br>product','good product'), ('good &amp; tasty','good & tasty'),
    ('very    good','very good'), ('Visit https://example.com','visit'),
    ('Delivery took 15 days','delivery took 15 days'),
])
def test_preprocessing(raw, expected):
    assert normalize_review(raw) == expected

@pytest.mark.parametrize('bad',[None, 123, []])
def test_preprocessing_invalid(bad):
    with pytest.raises(TypeError):
        normalize_review(bad)

def test_feature_configuration():
    v = build_vectorizer()
    assert 'not good' in v.build_analyzer()("This isn't good")
    matrix = v.fit_transform(['not good taste', 'not good product', 'not good food', 'nice taste', 'nice food', 'nice product'])
    from scipy.sparse import issparse
    assert issparse(matrix)
    assert matrix.shape[1] > 0
    before = dict(v.vocabulary_)
    new = v.transform(['unseenword not good'])
    assert new.shape[1] == matrix.shape[1]
    assert v.vocabulary_ == before

@pytest.mark.parametrize('review,expected', [
    ('The food has poor quality.', 'Product Quality'),
    ('My order arrived late.', 'Delivery & Logistics'),
    ('This item is too expensive.', 'Pricing'),
    ('Customer service was excellent.', 'Customer Service'),
    ('My refund was delayed.', 'Returns & Refunds'),
    ('I purchased this yesterday.', 'Other'),
    ('The experience was priceless.', 'Other'),
])
def test_categories(review,expected):
    assert categorize_feedback(review)['category'] == expected

def test_multiple_categories():
    r = categorize_feedback('Fast delivery and reasonable price.')
    assert set(r['categories']) == {'Delivery & Logistics','Pricing'}
    assert r['primary_tie'] is True
    assert r['category'] == 'Delivery & Logistics'

def test_overlap_and_repetition():
    assert categorize_feedback('poor quality')['category_score'] == 5
    assert categorize_feedback('refund refund refund')['category_score'] == 3

def test_threshold_and_evidence():
    assert categorize_feedback('delivery', threshold=3)['category'] == 'Other'
    r = categorize_feedback('poor quality')
    assert {'phrase':'poor quality','weight':5} in r['matched_evidence']['Product Quality']

@pytest.mark.parametrize('bad',['','   ','!!!',None,123])
def test_category_invalid(bad):
    with pytest.raises((TypeError,ValueError)):
        categorize_feedback(bad)

@pytest.fixture(params=['probability','decision'])
def toy_model(request):
    # Small independent fixture; the production artifact is tested separately.
    clf = LogisticRegression(max_iter=1000) if request.param == 'probability' else LinearSVC(random_state=42)
    model = make_pipeline(TfidfVectorizer(), clf)
    model.fit(['excellent taste','great quality','awful taste','bad quality','ordinary item','average product'],
              ['Positive','Positive','Negative','Negative','Neutral','Neutral'])
    return model

def test_single_and_bulk(toy_model):
    reviews = ['excellent taste','',None,'bad quality','ordinary item','!!!',123]
    df = analyze_reviews(reviews,toy_model,batch_size=2)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert df['Row'].tolist() == list(range(1,8))
    assert df['Status'].tolist() == ['Analyzed','Invalid','Invalid','Analyzed','Analyzed','Invalid','Invalid']
    valid = df[df.Status.eq('Analyzed')]
    assert valid.Sentiment.tolist() == toy_model.predict(valid.Review.tolist()).tolist()
    assert np.isfinite(valid.Sentiment_Score.astype(float)).all()
    assert (valid.Score_Gap >= 0).all()
    if hasattr(toy_model,'predict_proba'):
        assert valid.Sentiment_Score.between(0,1).all()
        assert valid.Score_Type.str.startswith('Predicted probability').all()
    else:
        assert valid.Score_Type.eq('Decision score').all()
    assert df.loc[df.Status.eq('Invalid'),'Error'].str.len().gt(0).all()
    single = analyze_feedback(reviews[0],toy_model)
    assert single['Sentiment'] == df.iloc[0].Sentiment
    assert single['Primary_Category'] == df.iloc[0].Primary_Category
    assert isinstance(json.loads(single['Matched_Evidence']),dict)

def test_invalid_and_empty_batch(toy_model):
    with pytest.raises(ValueError):
        analyze_feedback('',toy_model)
    with pytest.raises(ValueError):
        analyze_reviews(['good'],toy_model,batch_size=0)
    assert analyze_reviews([],toy_model).empty
    summary = summarize_feedback(analyze_reviews(['',None],toy_model))
    assert (summary['total'],summary['valid'],summary['invalid']) == (2,0,2)
    assert summary['sentiment']['Count'].sum() == 0
    assert recommend_actions(summary['business']) == []

def test_business_aggregation():
    df = pd.DataFrame([
        {'Status':'Analyzed','Sentiment':'Negative','Primary_Category':'Product Quality'},
        {'Status':'Analyzed','Sentiment':'Positive','Primary_Category':'Product Quality'},
        {'Status':'Analyzed','Sentiment':'Negative','Primary_Category':'Delivery & Logistics'},
        {'Status':'Analyzed','Sentiment':'Negative','Primary_Category':'Other'},
        {'Status':'Invalid','Sentiment':None,'Primary_Category':None},
    ])
    s = summarize_feedback(df)
    assert (s['total'],s['valid'],s['invalid']) == (5,4,1)
    assert s['sentiment']['Count'].sum() == 4
    assert s['sentiment']['Percentage'].sum() == pytest.approx(100)
    b = s['business'].set_index('Category')
    assert set(b.index) == set(CATEGORY_ORDER)
    assert b.loc['Product Quality','Negative_Rate'] == pytest.approx(50)
    assert b.loc['Delivery & Logistics','Negative_Rate'] == pytest.approx(100)
    assert pd.isna(b.loc['Pricing','Negative_Rate'])
    actions = recommend_actions(s['business'])
    assert {x[0] for x in actions} == {'Product Quality','Delivery & Logistics'}
