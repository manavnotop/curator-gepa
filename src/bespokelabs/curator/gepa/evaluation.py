"""Evaluation functions for GEPA prompt optimization."""

import re
from difflib import SequenceMatcher
from typing import Any, Callable, List, Optional


def default_evaluation_function(prompt: str, response: str, expected_output: Optional[Any] = None) -> float:
    """Default evaluation function that scores prompt quality.

    Args:
        prompt: The prompt string
        response: The model response
        expected_output: Expected output for scoring

    Returns:
        Score between 0 and 1, where higher is better
    """
    if expected_output is not None:
        # Calculate similarity to expected output
        similarity_score = _calculate_similarity_score(response, str(expected_output))
        # Consider response quality as well
        response_quality = _assess_response_quality(response)
        # Combine scores (50% similarity, 50% quality)
        final_score = 0.7 * similarity_score + 0.3 * response_quality
        return max(0.0, min(1.0, final_score))
    else:
        # Score based on response quality alone
        return _assess_response_quality(response)


def _calculate_similarity_score(response: str, expected: str) -> float:
    """Calculate similarity between response and expected output."""
    response_lower = response.lower().strip()
    expected_lower = expected.lower().strip()

    if not expected_lower and not response_lower:
        return 1.0
    if not expected_lower or not response_lower:
        return 0.0

    # Use SequenceMatcher for more sophisticated comparison
    similarity = SequenceMatcher(None, response_lower, expected_lower).ratio()

    # Also consider keyword overlap
    response_words = set(re.findall(r"\b\w+\b", response_lower))
    expected_words = set(re.findall(r"\b\w+\b", expected_lower))

    if expected_words:
        keyword_overlap = len(response_words.intersection(expected_words)) / len(expected_words)
        # Combine structural similarity and keyword overlap
        return (similarity + keyword_overlap) / 2
    else:
        return similarity


def _assess_response_quality(response: str) -> float:
    """Assess the quality of a response based on various metrics."""
    if not response or not response.strip():
        return 0.0

    # Normalize the response
    response = response.strip()

    # Length-based score (prefer responses that are not too short or too verbose)
    length_score = _score_length(len(response))

    # Check for basic structure (presence of periods, questions, etc.)
    structure_score = _score_structure(response)

    # Combine scores
    quality_score = 0.6 * length_score + 0.4 * structure_score
    return quality_score


def _score_length(length: int) -> float:
    """Score response length (prefer responses in a reasonable range)."""
    # Optimal range is roughly 20-500 characters
    if length < 10:
        return length / 10.0  # Very short responses get low scores
    elif 10 <= length <= 500:
        # Peak at around 100-200 characters
        if 50 <= length <= 200:
            return 1.0
        else:
            # Gradually decrease score for very long responses
            return max(0.5, 1.0 - (abs(length - 125) / 500))
    else:
        # For very long responses, prefer not too verbose
        return max(0.3, 1.0 - (length - 500) / 1000)


def _score_structure(response: str) -> float:
    """Score response structure based on punctuation and formatting."""
    score = 0.5  # Base score
    # Check for proper sentence structure
    sentences = re.split(r"[.!?]+", response)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) >= 1:
        score += 0.2  # At least one sentence
        if len(sentences) >= 2:
            score += 0.1  # Multiple sentences
    # Check for question marks, colons, semicolons, etc.
    if "?" in response:
        score += 0.1
    if ":" in response:
        score += 0.05
    if ";" in response:
        score += 0.05
    # Check for common structure indicators
    if any(word in response.lower() for word in ["first", "second", "finally", "therefore", "because", "however"]):
        score += 0.1
    return min(1.0, score)


def create_custom_evaluator(
    success_keywords: Optional[List[str]] = None, failure_keywords: Optional[List[str]] = None, expected_format: Optional[str] = None
) -> Callable:
    """Create a custom evaluation function with specific criteria.

    Args:
        success_keywords: Keywords that indicate a successful response
        failure_keywords: Keywords that indicate a failed response
        expected_format: Regex pattern for expected response format

    Returns:
        Evaluation function with custom criteria
    """

    def custom_evaluator(prompt: str, response: str, expected_output: Optional[Any] = None) -> float:
        base_score = default_evaluation_function(prompt, response, expected_output)

        # Apply custom criteria
        modifier = 0.0

        if success_keywords:
            for keyword in success_keywords:
                if keyword.lower() in response.lower():
                    modifier += 0.1

        if failure_keywords:
            for keyword in failure_keywords:
                if keyword.lower() in response.lower():
                    modifier -= 0.2

        if expected_format:
            if re.search(expected_format, response):
                modifier += 0.15

        # Ensure the final score is between 0 and 1
        final_score = base_score + modifier
        return max(0.0, min(1.0, final_score))

    return custom_evaluator
