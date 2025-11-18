"""Evolution strategies for GEPA."""

import random
from typing import Tuple

from bespokelabs.curator.gepa.optimizer import EvolutionConfig


def mutate_prompt(prompt: str, config: EvolutionConfig) -> str:
    """Apply mutation to a prompt string based on configuration."""
    if random.random() >= config.mutation_rate:
        return prompt

    # Choose a mutation strategy
    strategies = [_synonym_replacement, _instruction_modification, _context_addition, _restructuring]

    strategy = random.choice(strategies)
    return strategy(prompt)


def _synonym_replacement(prompt: str) -> str:
    """Replace words with synonyms."""
    words = prompt.split()
    if not words:
        return prompt

    # Common prompt words and their synonyms
    synonyms = {
        "analyze": ["examine", "study", "investigate", "evaluate"],
        "determine": ["find", "identify", "establish", "ascertain"],
        "write": ["create", "compose", "draft", "formulate"],
        "explain": ["describe", "clarify", "elaborate", "detail"],
        "provide": ["give", "offer", "supply", "furnish"],
        "think": ["consider", "reflect", "ponder", "contemplate"],
        "step": ["stage", "phase", "point", "aspect"],
        "carefully": ["thoroughly", "attentively", "diligently", "mindfully"],
    }

    # Find a word to replace
    replaced = False
    for i, word in enumerate(words):
        clean_word = word.strip(".,!?;:").lower()
        if clean_word in synonyms:
            new_word = random.choice(synonyms[clean_word])
            # Preserve capitalization
            if word[0].isupper():
                new_word = new_word.capitalize()
            words[i] = words[i].replace(clean_word, new_word)
            replaced = True
            break

    if not replaced and len(words) > 2:
        # If no known word found, replace a random word
        idx = random.randint(0, len(words) - 1)
        original_word = words[idx]
        # Generate a simple variation
        variations = [
            original_word + " carefully",
            "consider " + original_word,
            original_word + " in detail",
        ]
        words[idx] = random.choice(variations)

    return " ".join(words)


def _instruction_modification(prompt: str) -> str:
    """Modify how instructions are phrased."""
    modifications = [
        "Please ensure that your response includes: ",
        "Make sure to address: ",
        "Focus particularly on: ",
        "Pay special attention to: ",
        "Consider all aspects of: ",
        "Be comprehensive about: ",
    ]

    modification = random.choice(modifications)
    return f"{modification}{prompt}"


def _context_addition(prompt: str) -> str:
    """Add contextual information to the prompt."""
    contexts = [
        "Based on the following context: ",
        "According to standard practice: ",
        "Following best practices: ",
        "With consideration for: ",
        "Given the circumstances: ",
        "Taking into account: ",
    ]

    context = random.choice(contexts)
    if random.random() < 0.5:
        return f"{context}{prompt}"
    else:
        return f"{prompt} {context[:-2]}."


def _restructuring(prompt: str) -> str:
    """Restructure the prompt."""
    structures = [
        f"Task: {prompt}",
        f"Objective: {prompt}",
        f"Requirement: {prompt}",
        f"Action needed: {prompt}",
        f"Perform the following: {prompt}",
    ]

    return random.choice(structures)


def crossover_prompts(prompt1: str, prompt2: str, config: EvolutionConfig) -> Tuple[str, str]:
    """Perform crossover between two prompt strings."""
    if random.random() > config.crossover_rate:
        return prompt1, prompt2

    # Split both prompts into words
    words1 = prompt1.split()
    words2 = prompt2.split()

    if len(words1) < 2 or len(words2) < 2:
        return prompt1, prompt2

    # Single-point crossover
    split_point1 = random.randint(1, len(words1) - 1)
    split_point2 = random.randint(1, len(words2) - 1)

    child1 = " ".join(words1[:split_point1] + words2[split_point2:])
    child2 = " ".join(words2[:split_point2] + words1[split_point1:])

    return child1, child2
