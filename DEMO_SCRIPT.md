# ReviewIQ — 3–5 minute demo guide

Use your own words and show the working application. Read the actual model name and metrics on screen; do not use example numbers from earlier chats.

| Time | Screen | Suggested narration |
|---|---|---|
| 0:00–0:30 | Overview | ReviewIQ is a customer feedback intelligence system that helps an e-commerce business understand customer sentiment and the topics customers discuss. |
| 0:30–1:10 | Architecture / notebooks | I used Amazon Fine Food Reviews. Ratings 1–2 are negative, 3 neutral and 4–5 positive. After cleaning and duplicate checks, I created stratified training and testing partitions. I used TF-IDF with unigrams and bigrams, and compared Naive Bayes, Logistic Regression and Linear SVM. |
| 1:10–1:55 | Single Review Analysis | Enter “The product arrived late and I still have not received my refund.” Show the actual predicted sentiment, score, category and matched evidence. Explain that the classifier and weighted rule engine work independently, and a decision score is not a probability. |
| 1:55–2:45 | Bulk CSV Analysis | Upload `examples/sample_reviews.csv` or a prepared 1,000-review demo CSV. Select Text, analyze, filter results and download CSV. Show an invalid row if present. |
| 2:45–3:25 | Business Insights | Show the actual sentiment distribution and category counts. Explain the difference between negative review count and negative rate; recommendations suggest areas to investigate, not confirmed root causes. |
| 3:25–4:10 | Model Performance | State the actual selected model, held-out accuracy and macro F1. Explain why macro F1 matters with class imbalance. Show confusion matrix and discuss one actual error. Category agreement uses AI-assisted reference labels, not verified human ground truth. |
| 4:10–4:35 | VS Code tests / conclusion | Show real Pytest output. Mention limits: proxy labels, mixed opinions, food-domain data and rule coverage. Conclude with the value of an offline, explainable feedback application. |

## Recording checklist

- Start the app and prepare demo data before recording.
- Close unrelated windows, hide notifications and avoid exposing personal information.
- Record the screen with your voice, using Windows screen recording or a tool you already have.
- Check that the recording lasts 3–5 minutes, the text is readable and audio is clear.
- Save as `ReviewIQ_Demo.mp4` or use an accessible video link if allowed by the submission instructions.
