import json
from typing import Any
from pydantic import BaseModel, Field

class Question(BaseModel):
    question_id: int = Field(..., description="Unique ID of the question")
    category: str = Field(..., description="Category or topic of the prompt")
    turns: list[str] = Field(..., description="Sequential user instructions or conversation turns")

class GenerationMetrics(BaseModel):
    target_forward_times: list[float] | None = None
    draft_forward_times: list[float] | None = None
    accept_lengths: list[int] | None = None
    custom: dict[str, Any] = Field(default_factory=dict) # Для быстрого тестирования новых метрик

class Answer(BaseModel):
    new_tokens: list[int]
    wall_time: list[float]
    metrics: list[GenerationMetrics]
    turns: list[str]

class AnswerInfo(BaseModel):
    question_id: int
    category: str
    answer_id: str
    answer: Answer
    tstamp: float
