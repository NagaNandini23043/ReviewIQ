import re
import html


def normalize_review(text: str) -> str:
    """
    Normalize customer review text while preserving
    important sentiment-related information.
    """

    if not isinstance(text, str):
        raise TypeError("Review text must be a string")

    # Decode HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)

    # Convert to lowercase
    text = text.lower()

    # Normalize apostrophes
    text = text.replace("’", "'")

    # Handle common negative contractions
    contractions = {
        "can't": "can not",
        "won't": "will not",
        "shan't": "shall not",
        "cannot": "can not"
    }

    for original, replacement in contractions.items():
        text = re.sub(
            rf"\b{re.escape(original)}\b",
            replacement,
            text
        )

    # Handle remaining negative contractions
    text = re.sub(r"n't\b", " not", text)

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text