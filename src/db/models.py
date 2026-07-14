from beanie import Document, Indexed
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    tool_name: str
    args: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[str] = None
    status: str
    duration: float = 0.0
    error: Optional[str] = None


class QualitativeParam(BaseModel):
    parameter: str
    content: str
    weightage: int = Field(default=5, ge=1, le=10)


class QuantitativeCriterion(BaseModel):
    category: str
    metric: str
    metric_name: str
    metric_type: Literal["number", "currency", "percentage", "date", "text"]
    operator: Literal["gt", "gte", "lt", "lte", "eq", "neq", "between", "before", "after"]
    value: Any
    value_upper: Optional[Any] = None
    weightage: int = Field(default=5, ge=1, le=10)


class Persona(BaseModel):
    philosophy_and_mindset: str = ""


class Configuration(BaseModel):
    market_options: List[str] = []
    asset_class: List[str] = []
    universe_cap: List[str] = []
    universe_sector: List[str] = []


class EvaluationSection(BaseModel):
    qualitative: List[QualitativeParam] = []
    quantitative: List[QuantitativeCriterion] = []


class Profile(Document):
    name: Indexed(str, unique=True)
    source: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    persona: Persona = Field(default_factory=Persona)
    configuration: Configuration = Field(default_factory=Configuration)
    asset_evaluation: EvaluationSection = Field(default_factory=EvaluationSection)
    macro_evaluation: EvaluationSection = Field(default_factory=EvaluationSection)

    class Settings:
        name = "profiles"


class AnalysisRun(Document):
    analysis_id: Indexed(str, unique=True)
    symbol: str
    share_name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    profile: str
    source: str = ""

    persona: Persona = Field(default_factory=Persona)
    configuration: Configuration = Field(default_factory=Configuration)
    asset_evaluation: EvaluationSection = Field(default_factory=EvaluationSection)
    macro_evaluation: EvaluationSection = Field(default_factory=EvaluationSection)

    model: str
    status: str = "PENDING"
    total_score: float = 0.0
    quantitative_score: float = 0.0
    qualitative_score: float = 0.0
    error: Optional[str] = None
    runs: Dict[str, Any] = Field(default_factory=dict)
    documents: List[str] = []
    web_search: bool = False
    web_sources: List[str] = []
    duration: float = 0.0
    end_time: Optional[float] = None

    class Settings:
        name = "analysis_runs"
