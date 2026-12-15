"""Aggregate review-level predictions into descriptive business insights."""
import numpy as np
import pandas as pd
from src.category_rules import CATEGORY_ORDER

SENTIMENT_ORDER = ['Positive', 'Neutral', 'Negative']
ACTIONS = {
    'Product Quality': 'Inspect product freshness, taste, defects and quality-control records.',
    'Delivery & Logistics': 'Review shipping delays, order accuracy and packaging issues.',
    'Pricing': 'Review price competitiveness, discounts and perceived value.',
    'Customer Service': 'Investigate response times, escalation paths and support quality.',
    'Returns & Refunds': 'Review refund turnaround times and return procedures.',
    'Other': 'Read uncategorized reviews to identify missing topics or ambiguous feedback.'
}


def summarize_feedback(results):
    valid = results.loc[results['Status'].eq('Analyzed')].copy()
    counts = valid['Sentiment'].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
    sentiment = counts.rename('Count').rename_axis('Sentiment').reset_index()
    sentiment['Percentage'] = sentiment['Count'] / max(len(valid), 1) * 100
    matrix = pd.crosstab(valid['Primary_Category'], valid['Sentiment']).reindex(
        index=CATEGORY_ORDER, columns=SENTIMENT_ORDER, fill_value=0)
    matrix = matrix.rename_axis('Category')
    business = pd.DataFrame({'Total_Reviews': matrix.sum(axis=1),
                             'Negative_Reviews': matrix['Negative']})
    business['Negative_Rate'] = business['Negative_Reviews'] / business['Total_Reviews'].replace(0, np.nan) * 100
    business = business.reset_index().sort_values('Negative_Reviews', ascending=False, kind='stable')
    return {'total': len(results), 'valid': len(valid), 'invalid': len(results)-len(valid),
            'sentiment': sentiment, 'matrix': matrix, 'business': business}


def recommend_actions(business, limit=3):
    ranked = business[(business['Negative_Reviews'] > 0) & business['Category'].ne('Other')]
    return [(r.Category, int(r.Negative_Reviews), ACTIONS[r.Category])
            for r in ranked.head(limit).itertuples(index=False)]
