from pydantic import BaseModel, ConfigDict, Field, field_validator


class WeeklyCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    dataset_id: int = Field(gt=0)
    label: str = Field(default='下周晨检清单', min_length=2, max_length=140)
    settings: dict[str, float] = Field(default_factory=dict, max_length=20)


class ClaimCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    expected_revision: int = Field(ge=1)
    dates: list[str] = Field(min_length=1, max_length=7)


class LateRecord(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    date: str = Field(min_length=10, max_length=10)
    humidity_pct: float
    reading_type: str = '同口径补测'

    @field_validator('humidity_pct')
    @classmethod
    def _finite(cls, value: float) -> float:
        if value != value or value in (float('inf'), float('-inf')):
            raise ValueError('相对湿度须为有限数值')
        return value


class LateRecordsCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    expected_revision: int = Field(ge=1)
    records: list[LateRecord] = Field(min_length=1, max_length=200)


class WeeklyReviewCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    expected_revision: int = Field(ge=1)
    decision: str
    note: str = Field(min_length=4, max_length=1000)

    @field_validator('decision')
    @classmethod
    def _decision(cls, value: str) -> str:
        if value not in ('approved', 'rejected'):
            raise ValueError('复核决定须为 approved 或 rejected')
        return value
