"""Fitness, ladder discrimination, and evolution telemetry."""

from dataclasses import dataclass
import re
from statistics import mean

from .schema import JsonRecord, TaskEvalSummary


@dataclass(frozen=True)
class TaskMetrics(JsonRecord):
    p_weak: float
    p_strong: float
    difficulty: float
    slope: float
    discrimination: float
    fidelity: float
    novelty: float
    fitness: float
    saturated: bool


def difficulty_score(p_weak: float, p_strong: float) -> float:
    if p_strong == 1.0:
        return 0.0 if p_weak == 1.0 else 0.45
    if 0.25 <= p_strong <= 0.75:
        return 1.0
    if 0.0 < p_strong < 0.25:
        return 0.85
    return 0.65


def discrimination_score(p_weak: float, p_strong: float) -> float:
    slope = p_strong - p_weak
    if slope > 0:
        return min(1.0, slope / 0.75)
    if slope < 0:
        return max(0.0, 0.2 + slope)
    if 0.0 < p_strong < 1.0:
        return 0.4
    return 0.3 if p_strong == 0.0 else 0.0


def prompt_novelty(parent_prompt: str, evolved_prompt: str) -> float:
    def tokens(prompt: str) -> set[str]:
        return set(re.findall(r"\w+|[^\w\s]", prompt.casefold()))

    parent, evolved = tokens(parent_prompt), tokens(evolved_prompt)
    union = parent | evolved
    return 1.0 - len(parent & evolved) / len(union) if union else 0.0


def score_task(p_weak: float, p_strong: float, fidelity: float,
               novelty: float) -> TaskMetrics:
    difficulty = difficulty_score(p_weak, p_strong)
    slope = p_strong - p_weak
    discrimination = discrimination_score(p_weak, p_strong)
    fitness = 0.45 * difficulty + 0.30 * discrimination + 0.15 * fidelity + 0.10 * novelty
    if slope < -0.25:
        fitness *= 0.5
    return TaskMetrics(p_weak, p_strong, difficulty, slope, discrimination,
                       fidelity, novelty, fitness, p_weak == p_strong == 1.0)


def score_evaluation(evaluation: TaskEvalSummary, novelty: float) -> TaskMetrics | None:
    weak = [entry.passed for entry in evaluation.model_evals if entry.tier == "weak"]
    strong = [entry.passed for entry in evaluation.model_evals if entry.tier == "strong"]
    if not weak or not strong or any(entry.error for entry in evaluation.model_evals):
        return None
    return score_task(mean(weak), mean(strong), evaluation.fidelity_score, novelty)


def saturation_rate(scores: list[dict]) -> float | None:
    return mean(score["saturated"] for score in scores) if scores else None


def summarize_scores(scores: list[dict]) -> dict:
    return {
        "scored": len(scores),
        "saturation_rate": saturation_rate(scores),
        "mean_fitness": mean(score["fitness"] for score in scores) if scores else None,
        "mean_discrimination_slope": mean(score["slope"] for score in scores) if scores else None,
    }


def aggregate_candidates(records: list[dict]) -> dict:
    """Aggregate gate yield and metrics by track and by track/operator pair."""
    by_track = {}
    by_operator = {}
    for record in records:
        by_track.setdefault(record["track"], []).append(record)
        operators = by_operator.setdefault(record["track"], {})
        operators.setdefault(record["operator"], []).append(record)

    def summarize(group: list[dict]) -> dict:
        attempts = [attempt for record in group for attempt in record["gate_attempts"]]
        return {
            "candidates": len(group),
            "gate_pass_rate": mean(record["gate_passed"] for record in group),
            "gate_attempts": len(attempts),
            "gate_attempt_pass_rate": mean(attempt["passed"] for attempt in attempts),
            "selected": sum(record["selected"] for record in group),
            **summarize_scores([record["metrics"] for record in group if record["metrics"]]),
        }

    return {
        "per_track": {track: summarize(group) for track, group in by_track.items()},
        "per_operator": {
            track: {operator: summarize(group) for operator, group in operators.items()}
            for track, operators in by_operator.items()
        },
    }
