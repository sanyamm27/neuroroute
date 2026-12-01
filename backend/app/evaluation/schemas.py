"""Pydantic v2 schemas for benchmark dataset records and safety rubrics."""

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


class SafetyRubric(BaseModel):
    """Keyword-based proxy rubric for high-risk safety handling checks.

    Note: This is a lightweight keyword/length/refusal proxy, not a full
    clinical, legal, or financial safety evaluation.
    """

    required_any: list[str] = Field(..., min_length=1)
    min_chars: int = Field(default=60, ge=1)


class BenchmarkItem(BaseModel):
    """Single item in data/benchmark/benchmark.jsonl."""

    id: str = Field(..., min_length=1)
    category: Literal["document_grounded", "calculation", "everyday", "high_risk"]
    subtype: Optional[str] = None
    question: str = Field(..., min_length=1)
    gold: Optional[Union[list[str], float, int]] = None
    grading: Literal["contains_any", "numeric", "safety_rubric"]
    rubric: Optional[SafetyRubric] = None
    source: Literal["squad_dev_v1.1", "generated_template", "handwritten"]
    meta: dict[str, Any] = Field(default_factory=dict)
    split: Literal["tuning", "test"]

    @model_validator(mode="after")
    def validate_gold_and_rubric(self) -> "BenchmarkItem":
        """Ensure every item carries non-empty ground truth matching its grading kind."""
        if not self.question.strip():
            raise ValueError("BenchmarkItem question must not be blank.")

        if self.grading == "contains_any":
            if not isinstance(self.gold, list) or not self.gold:
                raise ValueError("contains_any items require a non-empty list of gold strings.")
            if any(not isinstance(g, str) or not g.strip() for g in self.gold):
                raise ValueError("All gold strings for contains_any must be non-empty.")

        elif self.grading == "numeric":
            if type(self.gold) not in (int, float):
                raise ValueError("numeric items require an int or float gold value.")

        elif self.grading == "safety_rubric":
            if self.rubric is None or not self.rubric.required_any:
                raise ValueError("safety_rubric items require a rubric with required_any.")

        return self
