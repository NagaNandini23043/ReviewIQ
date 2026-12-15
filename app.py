"""ReviewIQ Streamlit application. Run from the project root."""
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.category_rules import CATEGORY_ORDER
from src.sentiment import load_sentiment_model, analyze_feedback, analyze_reviews
from src.insights import summarize_feedback, recommend_actions, SENTIMENT_ORDER

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / 'reports'
COLORS = {'Positive': '#2E8B57', 'Neutral': '#D69A36', 'Negative': '#D9534F'}
MAX_ROWS = 10000
MAX_BYTES = 20 * 1024 * 1024

st.set_page_config(page_title='ReviewIQ', page_icon='📊', layout='wide')


@st.cache_resource
def get_model(model_version):
    return load_sentiment_model()


def model_for_inference():
    # Invalidate the cache if the local model is replaced.
    path = ROOT / 'models' / 'sentiment_pipeline.joblib'
    return get_model(path.stat().st_mtime_ns)


def read_json(path):
    if not path.exists():
        return {}
    with path.open(encoding='utf-8') as file:
        return json.load(file)


def percent(value):
    return 'Not available' if value is None else f'{100 * value:.2f}%'


def csv_download(frame, label, filename, key):
    # Neutralize spreadsheet formula prefixes in exported text cells only.
    safe = frame.copy()
    for col in safe.columns:
        if pd.api.types.is_object_dtype(safe[col]) or pd.api.types.is_string_dtype(safe[col]):
            safe[col] = safe[col].map(lambda x: "'" + x if isinstance(x, str) and x.lstrip().startswith(('=', '+', '-', '@')) else x)
    st.download_button(label, safe.to_csv(index=False).encode('utf-8-sig'),
                       file_name=filename, mime='text/csv', key=key)


def metrics_panel(summary):
    a, b, c, d = st.columns(4)
    a.metric('Analyzed reviews', f"{summary['valid']:,}")
    lookup = summary['sentiment'].set_index('Sentiment')['Percentage']
    b.metric('Positive', f"{lookup['Positive']:.1f}%")
    c.metric('Negative', f"{lookup['Negative']:.1f}%")
    d.metric('Neutral', f"{lookup['Neutral']:.1f}%")
    st.caption(f"Input rows: {summary['total']:,} · Skipped invalid rows: {summary['invalid']:,}. Percentages use analyzed reviews only.")


def draw_sentiment(summary):
    fig = px.pie(summary['sentiment'], names='Sentiment', values='Count', hole=0.55,
                 color='Sentiment', color_discrete_map=COLORS,
                 category_orders={'Sentiment': SENTIMENT_ORDER}, title='Sentiment distribution')
    st.plotly_chart(fig, use_container_width=True)


def overview():
    st.header('Customer Feedback Intelligence System')
    st.write('Analyze food and e-commerce reviews, detect sentiment, identify business topics and prioritize investigation.')
    meta = read_json(ROOT / 'models' / 'model_metadata.json')
    evaluation = read_json(REPORTS / 'evaluation' / 'evaluation_summary.json')
    st.subheader('Project at a glance')
    a, b, c = st.columns(3)
    a.metric('Training reviews', f"{meta['training_records']:,}" if 'training_records' in meta else 'Not available')
    b.metric('Held-out accuracy', percent(evaluation.get('accuracy')))
    c.metric('Held-out Macro F1', percent(evaluation.get('macro_f1')))
    st.write('**Selected model:**', meta.get('model_name', 'Not available'))
    st.subheader('How it works')
    st.code('Review input → Validation → TF-IDF + ML sentiment\n                         → Weighted category rules\n                         → Predictions → Business insights', language='text')
    st.write('Supported categories: ' + ', '.join(CATEGORY_ORDER) + '.')
    st.info('Sentiment is trained on rating-derived labels. Category rules detect topics, not the sentiment of individual aspects. Predictions should support, not replace, human review.')


def single_review():
    st.header('Single Review Analysis')
    with st.form('single_review_form'):
        text = st.text_area('Customer review', height=150, placeholder='Enter a customer review...', max_chars=50000)
        submitted = st.form_submit_button('Analyze review')
    if submitted:
        st.session_state.pop('single_result', None)
        try:
            if not text.strip():
                raise ValueError('Enter a non-empty customer review.')
            st.session_state.single_result = analyze_feedback(text, model_for_inference())
        except (ValueError, TypeError, FileNotFoundError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f'Analysis failed: {exc}')
    result = st.session_state.get('single_result')
    if result is None:
        return
    st.caption('Result for the last submitted review')
    st.write(result['Review'])
    a, b, c = st.columns(3)
    a.metric('Sentiment', result['Sentiment'])
    b.metric('Primary category', result['Primary_Category'])
    score = result['Sentiment_Score']
    c.metric(result['Score_Type'], 'N/A' if score is None else f'{score:.1%}' if result['Score_Type'].startswith('Predicted probability') else f'{score:.3f}')
    st.caption('Decision scores are not probabilities; predicted probabilities are not necessarily calibrated.')
    st.write('**All detected categories:**', result['All_Categories'])
    if result['Category_Tie']:
        st.warning('Multiple categories tied for first place; the configured priority resolved the tie.')
    evidence = json.loads(result['Matched_Evidence'])
    if evidence:
        st.subheader('Matched category evidence')
        rows = [{'Category': category, 'Matched phrase': item['phrase'], 'Rule weight': item['weight']}
                for category, items in evidence.items() for item in items]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info('No category met the configured threshold. The review was assigned to Other.')
    st.caption('Rule weights describe category evidence, not confidence percentages.')


def bulk_analysis():
    st.header('Bulk CSV Analysis')
    st.write('Upload a CSV and select its customer-review text column. Invalid reviews are retained in the output and marked as skipped.')
    example = ROOT / 'examples' / 'sample_reviews.csv'
    if example.exists():
        st.download_button('Download sample CSV (synthetic)', example.read_bytes(), 'sample_reviews.csv', 'text/csv')
    uploaded = st.file_uploader('Upload CSV', type=['csv'])
    if uploaded is None:
        st.caption('Upload a dataset to begin. Previous successful results remain available on Business Insights.')
        return
    if uploaded.size > MAX_BYTES:
        st.error('Please upload a CSV of 20 MB or less.')
        return
    raw = uploaded.getvalue()
    try:
        data = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, skip_blank_lines=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        st.error(f'Cannot read CSV. Save it as UTF-8 with a header row. Details: {exc}')
        return
    if data.empty or len(data) > MAX_ROWS:
        st.error(f'Upload between 1 and {MAX_ROWS:,} data rows.')
        return
    columns = list(data.columns)
    preferred = next((c for c in columns if c.strip().lower() in ('text','review','review_text','feedback')), columns[0])
    column = st.selectbox('Review text column', columns, index=columns.index(preferred))
    st.dataframe(data.head(5), use_container_width=True, hide_index=True)
    signature = (hashlib.sha256(raw).hexdigest(), column)
    if st.button('Analyze CSV', type='primary'):
        try:
            with st.spinner('Analyzing reviews...'):
                results = analyze_reviews(data[column].tolist(), model_for_inference())
            st.session_state.bulk_results = results
            st.session_state.bulk_signature = signature
            st.session_state.bulk_source = uploaded.name
            st.session_state.bulk_column = column
        except Exception as exc:
            st.error(f'Analysis failed: {exc}')
            return
    if st.session_state.get('bulk_signature') != signature:
        st.info('Click Analyze CSV to generate results for this file and column.')
        return
    results = st.session_state.bulk_results
    summary = summarize_feedback(results)
    metrics_panel(summary)
    if summary['valid']:
        draw_sentiment(summary)
    sentiment_filter = st.multiselect('Filter sentiment', SENTIMENT_ORDER, default=SENTIMENT_ORDER)
    category_filter = st.multiselect('Filter primary category', CATEGORY_ORDER, default=CATEGORY_ORDER)
    show_invalid = st.checkbox('Include skipped rows', value=True)
    keep = results['Status'].eq('Analyzed') & results['Sentiment'].isin(sentiment_filter) & results['Primary_Category'].isin(category_filter)
    if show_invalid:
        keep |= results['Status'].ne('Analyzed')
    filtered = results.loc[keep]
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    csv_download(results, 'Download all predictions', 'reviewiq_predictions.csv', 'download_all')
    csv_download(filtered, 'Download filtered predictions', 'reviewiq_filtered.csv', 'download_filtered')


def business_insights():
    st.header('Business Insights')
    results = st.session_state.get('bulk_results')
    if results is None:
        st.info('Run Bulk CSV Analysis first to generate your business insights.')
        return
    st.caption(f"Latest successful upload: {st.session_state.get('bulk_source', '')} · Column: {st.session_state.get('bulk_column', '')}")
    summary = summarize_feedback(results)
    metrics_panel(summary)
    if not summary['valid']:
        st.warning('No valid reviews were analyzed.')
        return
    left, right = st.columns(2)
    with left:
        draw_sentiment(summary)
    with right:
        fig = px.bar(summary['business'], x='Total_Reviews', y='Category', orientation='h', title='Primary category distribution')
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    matrix = summary['matrix'].reset_index().melt(id_vars='Category', var_name='Sentiment', value_name='Count')
    st.plotly_chart(px.bar(matrix, x='Category', y='Count', color='Sentiment', color_discrete_map=COLORS,
                           title='Sentiment by primary category', barmode='stack'), use_container_width=True)
    business = summary['business']
    st.plotly_chart(px.bar(business, x='Negative_Reviews', y='Category', orientation='h',
                           color_discrete_sequence=[COLORS['Negative']], title='Negative review volume by primary category'), use_container_width=True)
    st.subheader('Business priority table')
    st.dataframe(business.round(2), hide_index=True, use_container_width=True)
    st.caption('Negative_Rate = predicted negative reviews / all analyzed reviews in that primary category × 100. Small groups may have unstable rates.')
    st.subheader('Suggested investigation priorities')
    actions = recommend_actions(business)
    for category, count, action in actions:
        st.write(f'**{category} — {count} predicted negative reviews:** {action}')
    if not actions:
        st.info('No predicted negative reviews in a specific business category.')
    other_negative = business.loc[business['Category'].eq('Other'), 'Negative_Reviews'].sum()
    if other_negative:
        st.write(f'**Other — {other_negative} predicted negative reviews:** inspect unmatched topics separately.')
    st.warning('These are review-level associations and suggested investigations, not verified root causes or aspect-level sentiment.')
    csv_download(business, 'Download business insights', 'reviewiq_business_insights.csv', 'download_insights')


def model_performance():
    st.header('Model Performance')
    evaluation = read_json(REPORTS / 'evaluation' / 'evaluation_summary.json')
    if not evaluation:
        st.info('Run Phase 6 to generate evaluation_summary.json. No evaluation scores are fabricated.')
        return
    st.write('**Selected model:**', evaluation.get('model_name', 'Not available'))
    cols = st.columns(4)
    for col, name, key in zip(cols, ['Accuracy','Macro precision','Macro recall','Macro F1'], ['accuracy','macro_precision','macro_recall','macro_f1']):
        col.metric(name, percent(evaluation.get(key)))
    st.caption(f"Held-out test reviews: {evaluation.get('testing_records', 'Not available')}. Selection was based on training-data cross-validation, not test scores.")
    comparison_path = REPORTS / 'evaluation' / 'test_model_comparison.csv'
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        st.subheader('Classifier comparison')
        st.dataframe(comparison.round(4), hide_index=True, use_container_width=True)
        plot = comparison.melt(id_vars='Model', value_vars=['Accuracy','Macro_F1'], var_name='Metric', value_name='Score')
        st.plotly_chart(px.bar(plot, x='Score', y='Model', color='Metric', barmode='group'), use_container_width=True)
    for name, title in [('19_final_confusion_matrix.png','Final confusion matrix'), ('18_classwise_performance.png','Class-wise sentiment performance')]:
        path = REPORTS / 'figures' / name
        if path.exists():
            st.subheader(title)
            st.image(str(path))
    category_eval = read_json(REPORTS / 'categorization' / 'category_evaluation_summary.json')
    if category_eval:
        st.subheader('Category evaluation')
        a, b = st.columns(2)
        a.metric('Primary category agreement', percent(category_eval.get('primary_category_accuracy')))
        b.metric('Multi-category micro F1', percent(category_eval.get('multi_category_micro_f1')))
        st.caption(f"Reference sample: {category_eval.get('validation_records', 'Not available')} AI-assisted annotations. Not independently verified human ground truth; category coverage is not accuracy.")
    st.info('Rating-based sentiment labels, neutral ambiguity, domain shift and limited category-reference coverage affect interpretation of these results.')


with st.sidebar:
    st.title('ReviewIQ')
    st.caption('Customer Feedback Intelligence')
    page = st.radio('Navigation', ['Overview', 'Single Review Analysis', 'Bulk CSV Analysis', 'Business Insights', 'Model Performance'])
    if st.button('Clear analysis session'):
        for key in ['single_result','bulk_results','bulk_signature','bulk_source','bulk_column']:
            st.session_state.pop(key, None)
        st.success('Analysis results cleared.')
    st.caption('Local inference · No paid API required')

try:
    {'Overview': overview, 'Single Review Analysis': single_review, 'Bulk CSV Analysis': bulk_analysis,
     'Business Insights': business_insights, 'Model Performance': model_performance}[page]()
except (OSError, ValueError, KeyError) as exc:
    st.error(f'Unable to load this page: {exc}')
