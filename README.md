# ReviewIQ — Customer Feedback Intelligence System

**VIDHYA 2026–2027 | Technical Screening | Assignment 2**

ReviewIQ converts unstructured customer reviews into sentiment predictions, explainable business categories and descriptive feedback summaries. It combines classical NLP and machine learning with a weighted rule engine and a Streamlit interface. No paid API or cloud service is needed at runtime.

## Architecture

```mermaid
flowchart TD
    A[Single review or CSV] --> B[Input validation]
    B --> C[Saved TF-IDF and ML pipeline]
    B --> D[Weighted phrase categorization]
    C --> E[Unified predictions and scores]
    D --> E
    E --> F[Business summaries and recommendations]
    E --> G[Streamlit interface and CSV export]
    F --> G
```

## Dataset and assumptions

- Dataset: [Amazon Fine Food Reviews](https://www.kaggle.com/snap/amazon-fine-food-reviews).
- Download the original `Reviews.csv` into `data/raw/Reviews.csv` (create folders if needed). Check the dataset's terms before redistribution.
- Sentiment reference labels: ratings 1–2 = Negative, 3 = Neutral, 4–5 = Positive. These are rating-derived proxy labels, not manually verified textual sentiments.
- Data preparation removes missing/empty text, invalid ratings, duplicates and conflicting ratings for normalized duplicate texts. The planned working sample is 30,000 records, stratified by sentiment, with an 80:20 stratified train/test split and seed 42. Actual counts are recorded in the generated report.
- Category reference labels are AI-assisted semantic annotations of a separate sample of 60 reviews from the training partition; they are not human-verified ground truth. Keep the annotated CSV available for evaluation, subject to redistribution terms.

## Installation and execution (Windows PowerShell)

From the repository root, use a Python version compatible with the original training environment. The model metadata records the scikit-learn version. Review `requirements-lock.txt` for portability before using it.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip check
python -m streamlit run app.py
```

Open http://localhost:8501. If the environment lock is not portable, use `requirements.txt` and match the model's recorded scikit-learn version, or regenerate the model using the notebooks. Only load trusted Joblib artifacts. The app requires `models/sentiment_pipeline.joblib`; overview/performance pages also use the generated reports.

## Reproduce the experiments

Select the virtual environment kernel in VS Code/Jupyter. Run notebooks in numeric order:

| Notebook | Purpose |
|---|---|
| `01_data_preparation.ipynb` | Clean data, construct rating-derived labels and sample |
| `02_exploratory_data_analysis.ipynb` | EDA, stratified split and exports |
| `03_feature_engineering.ipynb` | Inspect TF-IDF, sparse storage and vocabulary |
| `04_model_development.ipynb` | Compare candidates, tune and save final pipeline |
| `05_feedback_categorization.ipynb` | Category engine, bulk insights and reference agreement |
| `06_model_evaluation.ipynb` | Held-out sentiment evaluation and error analysis |

Preserve `data/processed/category_validation.csv` with its completed reference labels for notebook 05. Do not use predictions from the rule engine as its own reference labels. If the labelled file is not distributed, acquire the corresponding annotations or create and disclose a new evaluation sample. Run notebook 05 cells before its evaluation section to regenerate the sample only if necessary.

## Methodology

TF-IDF uses word unigrams and bigrams, a maximum vocabulary of 30,000, min_df=3, max_df=0.98, sublinear term frequency and L2 normalization. Custom preprocessing normalizes HTML, case, URLs and negation. Ratings are not input features. Multinomial Naive Bayes, Logistic Regression and LinearSVC are compared, including balanced variants of the linear models and a majority baseline. Five-fold stratified cross-validation fits the vectorizer within each fold. Macro F1 is the primary selection metric; GridSearchCV tunes the leading classifier. Final test metrics do not determine model selection.

The separate category engine covers Product Quality, Delivery & Logistics, Pricing, Customer Service, Returns & Refunds and Other. Weighted phrases, word boundaries, overlap control and repeated-evidence control yield a primary category, additional categories and evidence. The default acceptance threshold is 2; ties follow a fixed priority order. Other is the fallback. Rule scores are not probabilities.

## Using the application

- **Overview:** project and model information.
- **Single Review Analysis:** enter a review to see predicted sentiment, category, score and evidence.
- **Bulk CSV Analysis:** upload a CSV, select its text column and analyze (maximum 10,000 rows and 20 MB). Invalid inputs are retained and identified. Download prediction results.
- **Business Insights:** examine category counts, predicted negative rates and suggested investigation priorities. These are review-level summaries grouped by primary category, not aspect-level sentiment or verified root causes.
- **Model Performance:** inspect saved evaluation statistics, model comparison and category reference agreement.

Try `examples/sample_reviews.csv`. For a larger demo, create a sample from the training partition; do not treat that sample as independent test evidence.

## Evaluation and tests

Actual metrics are stored in `reports/evaluation/evaluation_summary.json`, `test_model_comparison.csv`, `final_classification_report.csv`, and `final_confusion_matrix.csv`. Category agreement is in `reports/categorization/category_evaluation_summary.json`. Review at least five actual incorrect sentiment predictions in `selected_error_analysis.csv`; automated reasons are hypotheses, not causal proof.

```powershell
python -m pytest tests/test_reviewiq_unit.py tests/test_reviewiq_project.py -v --junitxml=reports/evaluation/automated_tests.xml
python -m compileall -q src app.py tests
python scripts/generate_submission_report.py
```

Integration tests require the original generated train/test datasets, annotated category CSV, trained model and evaluation reports. Open `reports/ReviewIQ_Technical_Report.html` to view the report or print it to PDF. The generator lists missing evidence explicitly. It does not train models or change experimental results.

## Limitations

- Ratings are imperfect proxies; neutral and mixed opinions are difficult to classify.
- Imbalanced sentiment classes and food-domain vocabulary limit generalization. Exact normalized-text overlap was checked; near-duplicate reviews may remain.
- Full-dataset descriptive EDA preceded the split; vocabulary fitting and model selection use training data only.
- Cross-validation scores may be optimistic after selection and tuning. Test scores are held-out estimates.
- Category matching can miss implicit topics, misspellings and unknown expressions. The small AI-assisted reference sample is imbalanced and lacks primary examples of customer service and refunds; agreement does not establish accuracy on those categories.
- Predicted probabilities are not necessarily calibrated; SVM decision values are not percentages. Business suggestions require human investigation.

## References and AI assistance

Dataset: Amazon Fine Food Reviews (linked above). Libraries: [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [Streamlit](https://streamlit.io/), [Plotly](https://plotly.com/python/) and [Pytest](https://docs.pytest.org/).

ChatGPT assisted with implementation planning, code examples and generated modules, debugging guidance, category reference annotation, tests and documentation. The submission must accurately reflect the student's own implementation, verification and understanding. Review this disclosure and add any other reused code, tools or external references before submission. Do not claim that generated annotations are human-labelled or that tests passed unless the local results support it.
