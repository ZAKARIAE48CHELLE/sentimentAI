from datetime import date, datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator, model_validator

Label = Literal["positif", "neutre", "negatif"]
# naive UTC in DB -> ISO with Z
UtcDatetime = Annotated[datetime, PlainSerializer(lambda d: (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).isoformat().replace("+00:00", "Z"))]


def _ex(**kw):
    return ConfigDict(json_schema_extra={"examples": [kw]})


class ErrorBody(BaseModel):
    detail: str
    code: str
    errors: list[Any] | None = None
    model_config = _ex(detail="Droits insuffisants", code="FORBIDDEN")


ERRORS = {s: {"model": ErrorBody} for s in (400, 401, 403, 404, 413, 422, 500, 503)}


class Scores(BaseModel):
    positif: float
    neutre: float
    negatif: float


# ---- auth
class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=200)
    model_config = _ex(username="analyst", password="analyst-dev-pass")


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    username: str


class MeOut(BaseModel):
    id: int
    username: str
    role: str


# ---- sentiment
class PredictIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    source: str | None = Field(None, max_length=100)
    product: str | None = Field(None, max_length=100)
    model_config = _ex(text="Livraison rapide, produit conforme, je recommande !", source="site", product="casque")

    @field_validator("text")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be blank")
        return v


class PredictOut(BaseModel):
    id: int
    job_id: str
    label: Label
    scores: Scores
    confidence: float
    low_confidence: bool
    model_version: str
    predicted_at: UtcDatetime
    inference_ms: float


class CompareIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    model_config = _ex(text="Livraison rapide, produit conforme, je recommande !")

    @field_validator("text")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be blank")
        return v


class CompareItem(BaseModel):
    model_version: str
    classifier: str | None = None
    label: Label | None = None
    scores: Scores | None = None
    confidence: float | None = None
    low_confidence: bool | None = None
    inference_ms: float | None = None
    test_macro_f1: float | None = None
    error: str | None = None  # set when this model is unavailable; the others still answer


class CompareOut(BaseModel):
    text_length: int
    agreement: bool  # all available models predicted the same label
    results: list[CompareItem]


class BatchJsonIn(BaseModel):
    reviews: list[dict[str, Any]]  # rows validated one by one so a bad row doesn't fail the batch
    model_config = _ex(reviews=[{"text": "Très déçu", "source": "app", "date": "2026-11-02"}, {"text": "Correct sans plus"}])


class BatchResult(BaseModel):
    line: int
    id: int
    external_id: str | None = None
    label: Label
    scores: Scores
    confidence: float
    low_confidence: bool


class RowError(BaseModel):
    line: int
    field: str
    message: str


class BatchOut(BaseModel):
    job_id: str
    model_version: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    duration_ms: float
    results: list[BatchResult]
    errors: list[RowError]


class SourceStat(BaseModel):
    source: str
    total: int
    counts: dict[str, int]


class StatisticsOut(BaseModel):
    filters: dict[str, Any]
    total: int
    counts: dict[str, int]
    shares: dict[str, float]
    low_confidence_count: int
    by_source: list[SourceStat]
    by_model: list[dict[str, Any]]
    timeseries: list[dict[str, Any]]
    sources: list[str]
    model_versions: list[str]


# ---- twin
class Aggregate(BaseModel):
    total: int
    counts: dict[str, int]
    shares: dict[str, float]


class PeriodAggregate(Aggregate):
    period: str


class TwinStateOut(Aggregate):
    kind: Literal["observed"] = "observed"
    snapshot_id: int | None
    updated_at: UtcDatetime | None
    by_source: dict[str, Aggregate]
    by_product: dict[str, Aggregate]
    by_period: list[PeriodAggregate]


class _ScopeFilters(BaseModel):
    name: str | None = Field(None, max_length=200)
    date_from: date | None = None
    date_to: date | None = None
    source: str | None = Field(None, max_length=100)
    product: str | None = Field(None, max_length=100)

    @model_validator(mode="after")
    def _dates(self):
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be <= date_to")
        return self


class AddReviewsIn(_ScopeFilters):
    type: Literal["add_reviews"]
    label: Label
    percent: float = Field(gt=0, le=1000)
    model_config = _ex(type="add_reviews", label="negatif", percent=10, name="+10 % d'avis négatifs")


class ShiftShareIn(_ScopeFilters):
    type: Literal["shift_share"]
    from_label: Label
    to_label: Label
    points: float = Field(gt=0, le=100)
    model_config = _ex(type="shift_share", from_label="positif", to_label="negatif", points=5)

    @model_validator(mode="after")
    def _diff(self):
        if self.from_label == self.to_label:
            raise ValueError("from_label and to_label must differ")
        return self


SimulateIn = Annotated[AddReviewsIn | ShiftShareIn, Field(discriminator="type")]


class ScenarioOut(BaseModel):
    scenario_id: int
    kind: Literal["simulated"] = "simulated"
    name: str
    params: dict[str, Any]
    author: str
    created_at: UtcDatetime
    observed: Aggregate
    simulated: Aggregate
    delta_pp: dict[str, float]


class ScenarioPage(BaseModel):
    items: list[ScenarioOut]
    page: int
    page_size: int
    total: int


# ---- history
class HistoryItem(BaseModel):
    id: int
    job_id: str
    user: str
    text: str
    source: str | None
    product: str | None
    period_date: date
    label: Label
    scores: Scores
    confidence: float
    low_confidence: bool
    model_version: str
    predicted_at: UtcDatetime


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    page: int
    page_size: int
    total: int


class JobOut(BaseModel):
    job_id: str
    user: str
    kind: str
    filename: str | None
    total_rows: int
    valid_rows: int
    invalid_rows: int
    errors: list[Any]
    model_version: str
    duration_ms: float
    created_at: UtcDatetime


# ---- admin / misc
class UserOut(BaseModel):
    id: int
    username: str
    role: str
    is_active: bool
    created_at: UtcDatetime
    model_config = ConfigDict(from_attributes=True)


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=72)
    role: Literal["analyst", "admin"]
    model_config = _ex(username="analyste2", password="motdepasse-solide", role="analyst")


class UserPatch(BaseModel):
    is_active: bool


class ModelInfoOut(BaseModel):
    active_version: str | None
    loaded: bool
    labels: list[str]
    trained_at: str | None
    metrics: dict[str, Any]
    versions: list[dict[str, Any]] = []  # every registered model: version, classifier, trained_at, loaded, metrics, confusion_matrix


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
    db: str
