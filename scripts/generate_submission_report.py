"""Build a self-contained printable report from the local ReviewIQ artifacts."""
import base64
import csv
import html
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
WARNINGS = []
BODY = []

def esc(value):
    return html.escape(str(value), quote=True)

def add(s):
    BODY.append(s)

def para(s):
    add(f'<p>{esc(s)}</p>')

def section(title):
    add(f'<h2>{esc(title)}</h2>')

def load_json(path):
    try:
        return json.loads((ROOT/path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        WARNINGS.append(f'{path}: {exc}')
        return {}

def load_csv(path, required=True):
    try:
        with (ROOT/path).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    except (OSError, ValueError, csv.Error) as exc:
        if required:
            WARNINGS.append(f'{path}: {exc}')
        return []

def table(headers, rows):
    if not rows:
        para('No local results available for this table.')
        return
    add('<table><thead><tr>'+''.join(f'<th>{esc(x)}</th>' for x in headers)+'</tr></thead><tbody>')
    for row in rows:
        add('<tr>'+''.join(f'<td>{esc(x)}</td>' for x in row)+'</tr>')
    add('</tbody></table>')

def fmt(value, percent=False):
    try:
        v = float(value)
        if not math.isfinite(v):
            return 'N/A'
        return f'{v*100:.2f}%' if percent else f'{v:.4f}'.rstrip('0').rstrip('.')
    except (TypeError, ValueError):
        return 'N/A' if value in ('', None) else str(value)

def csv_table(path, columns=None, limit=20, numeric=()):
    rows = load_csv(path)
    if not rows:
        para(f'No data available: {path}')
        return
    cols = columns or list(rows[0])
    table([c or 'Label' for c in cols], [[fmt(r.get(c,'')) if c in numeric else r.get(c,'') for c in cols] for r in rows[:limit]])
    if len(rows)>limit:
        para(f'Showing {limit} of {len(rows)} rows; complete source: {path}.')

def figure(path, caption, required=True):
    file = ROOT/path
    if not file.is_file():
        if required:
            WARNINGS.append(f'Missing figure: {path}')
        return
    mime = 'image/jpeg' if file.suffix.lower() in ('.jpg','.jpeg') else 'image/png'
    data = base64.b64encode(file.read_bytes()).decode('ascii')
    add(f'<figure><img src="data:{mime};base64,{data}" alt="{esc(caption)}"><figcaption>{esc(caption)}</figcaption></figure>')

meta = load_json('models/model_metadata.json')
eval_ = load_json('reports/evaluation/evaluation_summary.json')
cat = load_json('reports/categorization/category_evaluation_summary.json')

section('1. Problem statement and objective')
para('E-commerce businesses receive large volumes of unstructured feedback. ReviewIQ identifies review-level sentiment, assigns business topics and summarizes recurring negative feedback to support investigation. The system addresses VIDHYA Assignment 2 using local, explainable components.')
section('2. Dataset preparation')
add('<p>Source: <a href="https://www.kaggle.com/snap/amazon-fine-food-reviews">Amazon Fine Food Reviews</a>. Ratings 1–2 are mapped to Negative, 3 to Neutral and 4–5 to Positive. Ratings are proxy labels, not verified textual sentiment.</p>')
para('The preparation notebook removes missing or empty review text, invalid ratings, conflicting normalized duplicate ratings and duplicate texts. Stratified sampling and an 80:20 train/test split use seed 42. Full-dataset descriptive EDA precedes the split, while vocabulary fitting and model selection use only training data.')
train, test = eval_.get('training_records'), eval_.get('testing_records')
if isinstance(train,int) and isinstance(test,int):
    table(['Partition','Records'], [['Training',train],['Testing',test],['Total',train+test]])
else:
    WARNINGS.append('Actual training/testing counts unavailable.')
section('3. Exploratory data analysis')
for path, title in [('sentiment_distribution.csv','Sentiment distribution'),('review_length_statistics.csv','Review length statistics'),('frequent_words.csv','Frequent training-review words'),('negative_words.csv','Frequent negative-review words'),('negative_bigrams.csv','Negative-review bigrams')]:
    add(f'<h3>{esc(title)}</h3>')
    csv_table('reports/eda/'+path,limit=10)
for file, title in [('01_sentiment_distribution.png','Sentiment distribution'),('03_average_review_length.png','Average review length'),('04_review_length_distribution.png','Review length density; longest 1% omitted only from the plot'),('05_frequent_words.png','Frequent training-review terms'),('06_negative_review_words.png','Negative-review terms'),('07_negative_bigrams.png','Negative-review bigrams')]:
    figure('reports/figures/'+file,title)
para('Interpretation: inspect the observed class distribution and compare review lengths using the exported values. Frequent negative-review terms identify vocabulary, not confirmed complaint causes. Imbalance motivates macro-averaged evaluation and class-weighted candidates.')
section('4. Architecture and feature engineering')
add('<div class="flow">Text or CSV → validation → saved TF-IDF + classifier / weighted topic rules → unified results → business summaries → Streamlit + CSV export</div>')
para('Preprocessing normalizes HTML, case, URLs, whitespace and negative contractions. TF-IDF uses word unigrams and bigrams, a maximum vocabulary of 30,000, min_df=3, max_df=0.98, sublinear term frequency and L2 normalization. Sparse matrices reduce memory demand. No rating or customer identifier enters the classifier.')
csv_table('reports/features/feature_engineering_summary.csv')
figure('reports/figures/08_feature_distribution.png','Learned unigram and bigram counts')
section('5. Model development and selection')
para('Multinomial Naive Bayes, Logistic Regression and Linear SVM are compared with a majority baseline and balanced versions of the linear classifiers. Five-fold stratified cross-validation fits the complete pipeline within each fold. GridSearchCV tunes the strongest initial candidate using Macro F1; the saved pipeline is selected before held-out testing.')
metrics = ['Accuracy','Macro_Precision','Macro_Recall','Macro_F1','Weighted_F1']
csv_table('reports/machine_learning/model_comparison.csv',['Model']+metrics,numeric=metrics)
table(['Selected pipeline','Value'],[[k,meta.get(k,'Unavailable')] for k in ['model_name','classifier','selection_metric','cv_macro_f1','vocabulary_size','sklearn_version','selected_parameters']])
csv_table('reports/machine_learning/hyperparameter_tuning.csv',limit=10)
figure('reports/figures/10_model_comparison.png','Cross-validation comparison')
section('6. Feedback categorization and business insights')
para('Weighted phrase matching supports Product Quality, Delivery & Logistics, Pricing, Customer Service, Returns & Refunds and Other. Specific phrases receive stronger weights. Word boundaries, overlap and repeated-evidence checks prevent common matching errors. A threshold of 2 accepts categories; deterministic tie-breaking selects a primary category. Other is a fallback. The rules provide evidence, not calibrated probabilities.')
table(['Reference evaluation','Observed result'],[['Reference reviews',cat.get('validation_records','Unavailable')],['Primary-category agreement',fmt(cat.get('primary_category_accuracy'),True)],['Multi-category micro F1',fmt(cat.get('multi_category_micro_f1'),True)],['Bulk category coverage (%)',fmt(cat.get('category_coverage'))],['Multi-category bulk reviews',cat.get('multi_category_reviews','Unavailable')]])
para('The 60 reference reviews were annotated with ChatGPT using semantic interpretation, not the rule engine. This is AI-reference agreement, not independently human-verified accuracy. The sample lacks primary customer service and returns/refunds examples. Coverage is a separate measure from agreement.')
csv_table('reports/categorization/business_insights.csv')
figure('reports/figures/14_sentiment_category_heatmap.png','Predicted sentiment by primary category (training demonstration sample)')
figure('reports/figures/16_category_confusion_matrix.png','Category agreement against AI-assisted reference labels')
section('7. Held-out evaluation')
table(['Metric','Observed result'],[[k.replace('_',' ').title(),fmt(eval_.get(k),True)] for k in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','cv_macro_f1','negative_recall','neutral_recall','positive_recall']])
csv_table('reports/evaluation/test_model_comparison.csv',['Model']+metrics,numeric=metrics)
csv_table('reports/evaluation/final_classification_report.csv')
figure('reports/figures/19_final_confusion_matrix.png','Final held-out sentiment confusion matrix')
figure('reports/figures/20_prediction_uncertainty.png','Top-two score gap versus prediction correctness')
para('Macro F1 gives equal importance to each sentiment class. The final classifier is chosen using training cross-validation, not test results. Score gaps are uncertainty indicators, not guarantees; probabilities may be uncalibrated and SVM decision values are not percentages.')
section('8. Actual error analysis')
errors = load_csv('reports/evaluation/selected_error_analysis.csv')
notes_path = REPORTS/'evaluation/error_analysis_notes.csv'
if errors and not notes_path.exists():
    notes_path.parent.mkdir(parents=True,exist_ok=True)
    with notes_path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['Case_ID','Reviewed_Explanation']); w.writeheader()
        w.writerows({'Case_ID':r.get('Case_ID',''),'Reviewed_Explanation':''} for r in errors)
notes = {r.get('Case_ID',''):r.get('Reviewed_Explanation','').strip() for r in load_csv('reports/evaluation/error_analysis_notes.csv',required=False)}
reviewed = sum(bool(notes.get(r.get('Case_ID',''))) for r in errors)
if reviewed < min(5,len(errors)) or len(errors)<5:
    WARNINGS.append('At least five actual incorrect predictions need case-specific reviewed explanations (or document fewer available errors). Fill reports/evaluation/error_analysis_notes.csv and regenerate.')
for i,r in enumerate(errors,1):
    case = r.get('Case_ID',str(i))
    add(f'<h3>Case {esc(case)} — {esc(r.get("Sentiment",""))} → {esc(r.get("Predicted_Sentiment",""))}</h3>')
    para(r.get('Text',''))
    para('Reference rating: '+r.get('Score','N/A')+'. Automated diagnostic hypothesis: '+r.get('Possible_Error_Reason','Not available'))
    para('Reviewed explanation: '+(notes.get(case) or 'Pending contextual verification.'))
section('9. Application and screenshots')
para('Streamlit supports single-review analysis, bulk CSV processing, topic evidence, score display, filters, business statistics and export. The saved pipeline is loaded rather than retrained. Batch inference uses 256 reviews per batch; uploads are limited to 10,000 rows and 20 MB. Invalid records are retained with errors. Business priorities are suggested investigations based on predicted negative review counts.')
for filename,title in [('01_overview.png','Overview'),('02_single_review.png','Single review'),('03_multiple_categories.png','Multiple categories'),('04_bulk_analysis.png','Bulk analysis'),('05_business_insights.png','Business insights'),('06_model_performance.png','Model performance'),('07_input_validation.png','Invalid input handling')]:
    figure('reports/screenshots/'+filename,title)
section('10. Code quality and reproducibility')
para('Reusable preprocessing, feature, model, categorization, inference and insights modules separate responsibilities. Unit tests check function behaviour; integration tests verify dataset integrity, model metadata, saved predictions and evaluation reproducibility. Dependencies and environment versions are recorded in requirements files.')
try:
    root = ET.parse(REPORTS/'evaluation/automated_tests.xml').getroot()
    cases = list(root.iter('testcase'))
    counts = {k:sum(c.find(k) is not None for c in cases) for k in ['failure','error','skipped']}
    if not cases or counts['failure'] or counts['error'] or counts['skipped']:
        WARNINGS.append('Test XML includes failures, errors, skips, or no executed cases; review before submission.')
    table(['Test outcome','Count'],[['Total',len(cases)],['Passed',len(cases)-sum(counts.values())],['Failed',counts['failure']],['Errors',counts['error']],['Skipped',counts['skipped']]])
except (OSError,ET.ParseError) as exc:
    WARNINGS.append(f'Actual automated test report unavailable: {exc}')
section('11. Limitations and conclusion')
para('Rating-derived labels can disagree with text. Neutral and mixed sentiments, sarcasm, class imbalance and food-domain bias limit generalization. Exact-text checks cannot exclude near duplicates. Category rules miss implicit topics and unfamiliar expressions; AI-assisted reference agreement has limited coverage and annotation bias. Overall review sentiment is not aspect sentiment. The system offers local, traceable feedback analysis, with outputs that require business and human verification.')
section('12. References and AI assistance')
para('Amazon Fine Food Reviews (dataset link in Section 2); scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Plotly, Streamlit, Pytest and Joblib (open-source libraries). See README for links and execution instructions.')
para('ChatGPT assisted with planning, implementation examples and modules, debugging guidance, category reference annotation, tests and documentation. The student should verify, understand and disclose all assistance and any additional reused material before submission.')

REPORTS.mkdir(exist_ok=True,parents=True)
output = REPORTS/'ReviewIQ_Technical_Report.html'
warning_html = ('<aside><strong>Draft — evidence requiring attention</strong><ul>'+''.join(f'<li>{esc(w)}</li>' for w in WARNINGS)+'</ul></aside>') if WARNINGS else '<p class="subtitle">All expected report inputs found. Review the content before submission.</p>'
style = '''@page{size:A4;margin:17mm}*{box-sizing:border-box}body{font:14px/1.55 Arial,sans-serif;color:#172b3a;max-width:900px;margin:36px auto;padding:0 24px}h1{font-size:34px;line-height:1.1;margin-bottom:10px;color:#12344b}h2{font-size:22px;color:#12344b;border-bottom:1px solid #b9cbd6;padding-bottom:6px;margin-top:32px;break-after:avoid}h3{font-size:16px;break-after:avoid}.subtitle{color:#526776}table{width:100%;border-collapse:collapse;font-size:12px;margin:14px 0 22px;overflow-wrap:anywhere}th,td{padding:7px 9px;border-bottom:1px solid #dce4e8;text-align:left;vertical-align:top}th{background:#e8eff3;color:#12344b}thead{display:table-header-group}tr{break-inside:avoid}figure{margin:20px 0;break-inside:avoid}img{max-width:100%;max-height:190mm;object-fit:contain;display:block;margin:auto}figcaption{font-size:12px;color:#526776;text-align:center;margin-top:5px}.flow{background:#eef3f6;padding:15px;border-left:4px solid #36637e;break-inside:avoid}aside{border:1px solid #b99050;background:#fff8ea;padding:15px;overflow-wrap:anywhere}a{color:#205d85}@media print{body{margin:0;padding:0;max-width:none}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}}'''
output.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>ReviewIQ Technical Report</title><style>'+style+'</style><body><header><p class="subtitle">FARM TO PLATE | VIDHYA 2026–2027 | ASSIGNMENT 2</p><h1>ReviewIQ</h1><p class="subtitle">Customer Feedback Intelligence System · Technical Report</p></header>'+warning_html+'\n'.join(BODY)+'</body></html>',encoding='utf-8')
print('Generated:',output)
print('Outstanding evidence warnings:',len(WARNINGS))
for w in WARNINGS: print('-',w)
