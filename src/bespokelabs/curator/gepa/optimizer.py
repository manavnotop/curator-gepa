"""GEPA Optimizer for automatic prompt evolution."""

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from bespokelabs.curator.gepa.evaluation import default_evaluation_function
from bespokelabs.curator.gepa.evolution import crossover_prompts, mutate_prompt
from bespokelabs.curator.llm.llm import LLM
from bespokelabs.curator.llm.prompt_formatter import PromptFormatter
from bespokelabs.curator.log import logger


@dataclass
class EvolutionConfig:
    """Configuration for the GEPA evolution process."""

    population_size: int = 10
    generations: int = 5
    mutation_rate: float = 0.1
    crossover_rate: float = 0.7
    tournament_size: int = 3
    elitism_count: int = 2


class GEPAOptimizer:
    """Genetic Evolution for Prompt Alchemy optimizer.

    This class implements a genetic algorithm to evolve prompts based on performance feedback.
    """

    def __init__(
        self,
        base_llm: LLM,
        config: EvolutionConfig = None,
        evaluation_function: Callable = None,
    ):
        """Initialize the GEPA optimizer."""
        self.base_llm = base_llm
        self.config = config or EvolutionConfig()
        self.evaluation_function = evaluation_function or default_evaluation_function
        self.prompt_func = base_llm.prompt

    def evolve_prompts(self, dataset: List[Dict], expected_outputs: Optional[List] = None, generations: Optional[int] = None) -> LLM:
        """Evolve prompts using genetic algorithm."""
        generations = generations or self.config.generations

        if expected_outputs and len(expected_outputs) != len(dataset):
            raise ValueError("Expected outputs length must match dataset length")

        initial_prompt = self._get_original_prompt()
        population = [initial_prompt] * self.config.population_size

        for i in range(1, self.config.population_size):
            population[i] = mutate_prompt(population[0], self.config)

        best_prompt = initial_prompt
        best_fitness = 0.0

        logger.info(f"Starting GEPA evolution with {generations} generations")

        for gen in range(generations):
            logger.info(f"Evolving generation {gen + 1}/{generations}")

            fitness_scores = []
            for prompt_idx, prompt in enumerate(population):
                logger.info(f"  Evaluating prompt {prompt_idx + 1}/{len(population)}: {prompt[:80]}...")
                total_score = 0.0

                for idx, data in enumerate(dataset):
                    test_llm = self._create_test_llm(self.base_llm, prompt)

                    try:
                        test_input_dict = {k: v for k, v in data.items() if k != "expected_output"}
                        test_input = [test_input_dict] if test_input_dict else [{"input": "test"}]

                        result = test_llm(test_input)

                        if len(result.dataset) > 0:
                            row = result.dataset[0]
                            if isinstance(row, dict):
                                response = None
                                for field_name in ["response", "output", "result", "answer", "completion"]:
                                    if field_name in row:
                                        response = str(row[field_name])
                                        break
                                if response is None:
                                    response = str(row)
                            else:
                                response = str(row)
                        else:
                            response = ""

                    except Exception as e:
                        logger.warning(f"Error evaluating prompt: {e}")
                        response = ""

                    expected = expected_outputs[idx] if expected_outputs else data.get("expected_output")
                    score = self.evaluation_function(prompt, response, expected)
                    total_score += score
                    logger.debug(f"    Data {idx}: score = {score:.3f}, response preview = '{response[:50]}...'")

                avg_score = total_score / len(dataset) if dataset else 0.0
                fitness_scores.append(avg_score)
                logger.info(f"  Prompt {prompt_idx + 1} final score: {avg_score:.3f}")

            max_fitness_idx = fitness_scores.index(max(fitness_scores))
            if fitness_scores[max_fitness_idx] > best_fitness:
                best_fitness = fitness_scores[max_fitness_idx]
                best_prompt = population[max_fitness_idx]
                logger.info(f"New best fitness: {best_fitness:.3f} with prompt: {best_prompt[:100]}...")

            new_population = []
            sorted_pop_fitness = sorted(
                zip(population, fitness_scores, strict=False),
                key=lambda x: x[1],
                reverse=True,
            )
            for i in range(min(self.config.elitism_count, len(population))):
                if i < len(sorted_pop_fitness):
                    new_population.append(sorted_pop_fitness[i][0])

            while len(new_population) < self.config.population_size:
                parent1, parent2 = self._select_parents(population, fitness_scores)
                child1, child2 = crossover_prompts(parent1, parent2, self.config)
                child1 = mutate_prompt(child1, self.config)
                child2 = mutate_prompt(child2, self.config)

                new_population.extend([child1, child2])

            new_population = new_population[: self.config.population_size]
            while len(new_population) < self.config.population_size:
                new_population.append(best_prompt)

            population = new_population

        logger.info(f"Evolution completed. Best fitness: {best_fitness:.3f}")
        return self._create_evolved_llm(best_prompt)

    def _select_parents(self, population: List[str], fitness_scores: List[float]) -> Tuple[str, str]:
        """Select parents using tournament selection."""

        def tournament_selection():
            tournament_indices = random.sample(range(len(population)), min(self.config.tournament_size, len(population)))
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            winner_idx = tournament_indices[tournament_fitness.index(max(tournament_fitness))]
            return population[winner_idx]

        parent1 = tournament_selection()
        parent2 = tournament_selection()
        while parent2 == parent1 and len(population) > 1:
            parent2 = tournament_selection()

        return parent1, parent2

    def _get_original_prompt(self) -> str:
        """Get the original prompt template from the base LLM."""
        try:
            sample_input = {"input": "test"}
            original_prompt = self.prompt_func(sample_input)
            if isinstance(original_prompt, str):
                return original_prompt
            elif isinstance(original_prompt, list) and len(original_prompt) > 0:
                if isinstance(original_prompt[0], dict) and "content" in original_prompt[0]:
                    return original_prompt[0]["content"]
                else:
                    return str(original_prompt)
            else:
                return str(original_prompt)
        except Exception as e:
            logger.warning(f"Could not extract original prompt: {e}, using default")
            return "Process the following input: {input}"

    def _create_test_llm(self, base_llm: LLM, test_prompt: str):
        """Create a temporary LLM with a test prompt."""

        class TestLLM(base_llm.__class__):
            def __init__(self, original_llm, prompt_str):
                prompt_formatter = getattr(original_llm, "prompt_formatter", None)
                gen_params = prompt_formatter.generation_params if prompt_formatter else {}
                sys_prompt = prompt_formatter.system_prompt if prompt_formatter else None
                response_format = prompt_formatter.response_format if prompt_formatter else original_llm.response_format

                super().__init__(
                    model_name=original_llm.model_name,
                    response_format=response_format,
                    batch=original_llm.batch_mode,
                    generation_params=gen_params,
                    system_prompt=sys_prompt,
                )

                self.test_prompt_str = prompt_str
                self.prompt = lambda x: self.test_prompt_str.format(**x) if isinstance(x, dict) else self.test_prompt_str
                if hasattr(self, "prompt_formatter") and isinstance(self.prompt_formatter, PromptFormatter):
                    self.prompt_formatter.prompt_func = self.prompt

        return TestLLM(base_llm, test_prompt)

    def _create_evolved_llm(self, best_prompt: str) -> LLM:
        """Create a new LLM instance with the evolved prompt."""

        class EvolvedLLM(self.base_llm.__class__):
            def __init__(self, original_llm, evolved_prompt):
                prompt_formatter = getattr(original_llm, "prompt_formatter", None)
                gen_params = prompt_formatter.generation_params if prompt_formatter else {}
                sys_prompt = prompt_formatter.system_prompt if prompt_formatter else None
                response_format = prompt_formatter.response_format if prompt_formatter else original_llm.response_format

                super().__init__(
                    model_name=original_llm.model_name,
                    response_format=response_format,
                    batch=original_llm.batch_mode,
                    generation_params=gen_params,
                    system_prompt=sys_prompt,
                )

                self.prompt = lambda input_data: evolved_prompt.format(**input_data) if isinstance(input_data, dict) else evolved_prompt
                if hasattr(self, "prompt_formatter") and isinstance(self.prompt_formatter, PromptFormatter):
                    self.prompt_formatter.prompt_func = self.prompt
                self._evolved_prompt = evolved_prompt

        evolved_llm = EvolvedLLM(self.base_llm, best_prompt)
        return evolved_llm
