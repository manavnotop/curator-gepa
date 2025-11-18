"""Example usage of GEPA (Genetic Evolution for Prompt Alchemy) in Curator.

This example demonstrates how to use the GEPA optimizer to automatically evolve better prompts
for LLM tasks.
"""

import os
from typing import Dict

from pydantic import BaseModel, Field

from bespokelabs import curator
from bespokelabs.curator.gepa.optimizer import EvolutionConfig


class Sentiment(BaseModel):
    """Schema describing the structured sentiment output."""

    sentiment: str = Field(description="Sentiment of the review (positive, negative, or neutral)")


class SentimentAnalyzer(curator.LLM):
    """LLM wrapper that evolves prompts for sentiment analysis."""

    response_format = Sentiment

    def prompt(self, input_data: Dict) -> str:
        """Return the base prompt used by the sentiment analyzer."""
        # This is the initial prompt that will be evolved by GEPA
        return f"Analyze the sentiment of this review: {input_data['review']}"

    def parse(self, input_data: Dict, response: Sentiment) -> Dict:
        """Convert the structured response back into the dataset format."""
        return {"review": input_data["review"], "sentiment": response.sentiment}


def example_basic_sentiment_analysis():
    """Basic example of using GEPA for sentiment analysis."""
    print("=== Basic GEPA Sentiment Analysis Example ===")

    # Sample dataset for training/evaluation
    training_data = [
        {"review": "This product is absolutely fantastic! I love it so much.", "expected_output": "positive"},
        {"review": "Terrible quality, waste of money, very disappointed.", "expected_output": "negative"},
        {"review": "It's okay, nothing special but does the job.", "expected_output": "neutral"},
        {"review": "Outstanding quality and fast delivery, highly recommend!", "expected_output": "positive"},
        {"review": "Poor customer service, broken item, very unsatisfied.", "expected_output": "negative"},
    ]

    # Create the base LLM
    analyzer = SentimentAnalyzer(model_name="gpt-4o-mini", response_format=Sentiment)

    print("Initial prompt:", analyzer.prompt({"review": "sample"}))

    # Evolve the prompts using GEPA
    evolved_analyzer = analyzer.evolve_prompts(
        dataset=training_data,
        generations=3,  # Use fewer generations for faster execution in example
        config=EvolutionConfig(
            population_size=6,  # Smaller population for faster execution
            mutation_rate=0.2,
            crossover_rate=0.6,
        ),
    )

    print("Evolved prompt:", evolved_analyzer.prompt({"review": "sample"}))

    # Test with new data
    test_data = [{"review": "Amazing product, exceeded my expectations!"}, {"review": "Not worth the price, quite disappointing."}]

    # Get results using evolved prompt
    results = evolved_analyzer(test_data)
    print("Evolved analyzer results:")
    for i, row in enumerate(results.dataset):
        print(f"  {test_data[i]['review'][:50]}... -> {row['sentiment']}")

    print()


def example_custom_evaluation():
    """Example with custom evaluation function."""
    print("=== Custom Evaluation GEPA Example ===")

    # Define a custom evaluation function
    def custom_sentiment_eval(prompt: str, response: str, expected_output: str = None) -> float:
        """Custom evaluation that checks if sentiment matches expected output."""
        if expected_output and expected_output.lower() in response.lower():
            return 1.0
        elif expected_output:
            return 0.0
        else:
            # If no expected output, score based on response quality
            return min(1.0, len(response) / 50)

    # Sample dataset
    training_data = [
        {"review": "This is the best purchase ever!", "expected_output": "positive"},
        {"review": "Worst product I've ever bought.", "expected_output": "negative"},
    ]

    # Create analyzer with custom evaluation
    analyzer = SentimentAnalyzer(model_name="gpt-4o-mini", response_format=Sentiment)

    # Evolve with custom evaluation
    evolved_analyzer = analyzer.evolve_prompts(dataset=training_data, generations=2, config=EvolutionConfig(population_size=4))

    print("Custom evaluation evolved prompt:", evolved_analyzer.prompt({"review": "sample"}))

    # Test the evolved analyzer
    test_data = [{"review": "Excellent quality and service!"}]
    results = evolved_analyzer(test_data)
    print("Result:", results.dataset[0])

    print()


def example_math_reasoning():
    """Example with mathematical reasoning task."""
    print("=== Math Reasoning GEPA Example ===")

    class MathSolution(BaseModel):
        answer: str = Field(description="The final answer to the math problem")
        steps: str = Field(description="The steps to solve the problem")

    class MathSolver(curator.LLM):
        response_format = MathSolution

        def prompt(self, input_data: Dict) -> str:
            return f"Solve this math problem step by step: {input_data['problem']}"

        def parse(self, input_data: Dict, response: MathSolution) -> Dict:
            return {"problem": input_data["problem"], "answer": response.answer, "steps": response.steps}

    # Training data for math problems
    training_data = [
        {"problem": "What is 15 + 27?", "expected_output": "42"},
        {"problem": "Calculate 24 * 5", "expected_output": "120"},
    ]

    # Create and evolve the math solver
    solver = MathSolver(model_name="gpt-4o-mini", response_format=MathSolution)

    evolved_solver = solver.evolve_prompts(dataset=training_data, generations=2, config=EvolutionConfig(population_size=4))

    print("Math solver evolved prompt:", evolved_solver.prompt({"problem": "sample"}))

    # Test evolved solver
    test_data = [{"problem": "What is 18 * 7?"}]
    results = evolved_solver(test_data)
    print("Math result:", results.dataset[0])

    print()


if __name__ == "__main__":
    # Check if we have API keys set up
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set your OPENAI_API_KEY environment variable to run these examples")
        print("Example: export OPENAI_API_KEY=your_key_here")
    else:
        print("Running GEPA examples...")

        try:
            example_basic_sentiment_analysis()
        except Exception as e:
            print(f"Basic example failed: {e}")

        try:
            example_custom_evaluation()
        except Exception as e:
            print(f"Custom evaluation example failed: {e}")

        try:
            example_math_reasoning()
        except Exception as e:
            print(f"Math reasoning example failed: {e}")

        print("GEPA examples completed!")
