from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.feature_engineering import build_vectorizer


RANDOM_STATE = 42


def build_pipeline(classifier):
    """
    Combine text preprocessing, TF-IDF feature
    extraction and classification into one pipeline.
    """

    return Pipeline([
        ("tfidf", build_vectorizer()),
        ("classifier", classifier)
    ])


def get_candidate_models():
    """
    Return candidate sentiment classification pipelines.
    """

    classifiers = {

        "Naive Bayes": MultinomialNB(
            alpha=1.0
        ),

        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=RANDOM_STATE
        ),

        "Logistic Regression Balanced": LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            max_iter=10000,
            random_state=RANDOM_STATE
        ),

        "Linear SVM Balanced": LinearSVC(
            C=1.0,
            max_iter=10000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )

    }

    return {
        name: build_pipeline(classifier)
        for name, classifier in classifiers.items()
    }