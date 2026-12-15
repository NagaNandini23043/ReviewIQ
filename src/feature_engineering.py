from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import normalize_review


def build_vectorizer() -> TfidfVectorizer:
    """
    Create an unfitted TF-IDF vectorizer for
    customer review sentiment classification.
    """

    vectorizer = TfidfVectorizer(

        preprocessor=normalize_review,

        lowercase=False,

        token_pattern=r"(?u)\b\w+\b",

        ngram_range=(1, 2),

        min_df=3,

        max_df=0.98,

        max_features=30000,

        sublinear_tf=True,

        norm="l2",

        stop_words=None

    )

    return vectorizer