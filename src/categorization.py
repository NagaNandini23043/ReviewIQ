import re

from src.preprocessing import normalize_review

from src.category_rules import (
    CATEGORY_RULES,
    CATEGORY_PRIORITY,
    DEFAULT_THRESHOLD
)


def prepare_category_text(text: str) -> str:
    """
    Normalize text specifically for rule matching.
    """

    text = normalize_review(text)

    # Replace punctuation with spaces
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def compile_category_rules():
    """
    Compile regex patterns once for efficient matching.
    """

    compiled = {}

    for category, rules in CATEGORY_RULES.items():

        compiled[category] = []

        for phrase, weight in rules.items():

            pattern = re.compile(
                r"(?<!\w)" +
                re.escape(phrase) +
                r"(?!\w)"
            )

            compiled[category].append(
                (phrase, weight, pattern)
            )

    return compiled


COMPILED_RULES = compile_category_rules()


def calculate_category_score(text, rules):
    """
    Calculate category score while avoiding
    overlapping and repeated evidence.
    """

    candidates = []

    for phrase, weight, pattern in rules:

        for match in pattern.finditer(text):

            candidates.append({
                "phrase": phrase,
                "weight": weight,
                "start": match.start(),
                "end": match.end()
            })

    # Prefer stronger and longer matches
    candidates.sort(
        key=lambda item: (
            -item["weight"],
            -(item["end"] - item["start"]),
            item["start"]
        )
    )

    accepted_matches = []
    used_phrases = set()
    used_spans = []

    for candidate in candidates:

        phrase = candidate["phrase"]
        start = candidate["start"]
        end = candidate["end"]

        # Do not count the same phrase repeatedly
        if phrase in used_phrases:
            continue

        # Check for overlapping text spans
        overlaps = any(
            start < used_end and end > used_start
            for used_start, used_end in used_spans
        )

        if overlaps:
            continue

        accepted_matches.append(candidate)

        used_phrases.add(phrase)
        used_spans.append((start, end))

    total_score = sum(
        item["weight"]
        for item in accepted_matches
    )

    evidence = [
        {
            "phrase": item["phrase"],
            "weight": item["weight"]
        }
        for item in accepted_matches
    ]

    return total_score, evidence


def categorize_feedback(
    text: str,
    threshold: int = DEFAULT_THRESHOLD
) -> dict:
    """
    Predict the primary and additional
    business categories of a customer review.
    """

    if not isinstance(text, str):
        raise TypeError("Review must be a string.")

    if not text.strip():
        raise ValueError("Review cannot be empty.")

    if threshold < 1:
        raise ValueError(
            "Threshold must be at least 1."
        )

    clean_text = prepare_category_text(text)

    if not clean_text:
        raise ValueError(
            "Review must contain meaningful text."
        )

    category_scores = {}
    matched_evidence = {}

    for category, rules in COMPILED_RULES.items():

        score, evidence = calculate_category_score(
            clean_text,
            rules
        )

        category_scores[category] = score

        matched_evidence[category] = evidence

    # Keep categories that meet the threshold
    detected_categories = [

        category

        for category, score
        in category_scores.items()

        if score >= threshold

    ]

    # Sort by score, with a deterministic tie-break
    detected_categories.sort(

        key=lambda category: (

            -category_scores[category],

            CATEGORY_PRIORITY.index(category)

        )

    )

    # Fallback for unsupported feedback
    if not detected_categories:

        return {

            "category": "Other",

            "categories": ["Other"],

            "category_score": 0,

            "category_scores": category_scores,

            "matched_evidence": {},

            "primary_tie": False

        }

    primary_category = detected_categories[0]

    primary_score = category_scores[
        primary_category
    ]

    primary_tie = sum(

        category_scores[category] == primary_score

        for category in detected_categories

    ) > 1

    return {

        "category": primary_category,

        "categories": detected_categories,

        "category_score": primary_score,

        "category_scores": category_scores,

        "matched_evidence": {

            category: matched_evidence[category]

            for category in detected_categories

        },

        "primary_tie": primary_tie

    }