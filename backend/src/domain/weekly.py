"""测齐七天的自然周差分模型，以及「周均约束」下的逐日预报分配。

周日版房要发下周晨检清单，因此本模块只用**测齐七天**的自然周（ISO 周，
周一至周日）的周均湿度建立一条周序列，另拟一份差分自回归模型（阶数可设）
预报目标周（下一自然周）的周均湿度。

周均约束必须落到七个自然日上：每天的预报留在 0–100%RH，七天均值严格等于
周预报。开门班可以先领走部分日期，领用值在后续重算中保持不变。日模型先给
出每天的还原值作为参考；周约束要求七天预报在可行域内尽量贴近这些还原值。
把 ``Σ(x[i] - restored[i])²`` 在「0≤x≤100、Σx=7W、领用日固定」下最小化，
其解正是对还原值做一次统一调整（水位法）后限幅：``x[i] = clip(restored[i] + λ)``，
λ 由七天均值唯一确定。得到的一组日预报再逐日递推——当日的预报作为次日的
锚值，调整后的实际变化进入下一阶输入。领用值与新的周预报不相容时本版无解，
应保留旧清单并标记冲突。
"""

from dataclasses import dataclass
from datetime import date
from math import isfinite
from statistics import mean

from .evaluation import forecast_future
from .model import DifferenceAR, TrainingPair, fit_difference_ar, predict_level, training_pairs


WEEKDAY_LABELS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
WEEKLY_MINIMUM_BASE = 4
EXACT_TOLERANCE = 1e-9
SUM_TOLERANCE = 1e-7


@dataclass(frozen=True)
class WeekPoint:
    """一个测齐七天的自然周及其周均湿度。"""

    monday: int
    value: float


@dataclass(frozen=True)
class WeeklyForecast:
    """目标周的周均预报及周差分模型。"""

    target_monday: int
    raw_mean: float
    mean: float
    boundary: str
    model: DifferenceAR
    sample_count: int
    steps: int
    points: tuple[WeekPoint, ...]
    path: tuple[tuple[int, float, float], ...]

    @property
    def target_sunday(self) -> int:
        return self.target_monday + 6


@dataclass(frozen=True)
class Allocation:
    """周均约束下的一组日预报。"""

    values: tuple[float, ...]
    shift: float
    objective: float


@dataclass(frozen=True)
class PlanDay:
    """目标周内某一天的预报与交班安排。"""

    day: int
    restored: float | None
    adjustment: float | None
    forecast: float | None
    applied_change: float | None
    claimed: bool
    claimed_value: float | None
    boundary: str | None
    status: str
    action: str

    @property
    def weekday(self) -> str:
        return WEEKDAY_LABELS[date.fromordinal(self.day).weekday()]


@dataclass(frozen=True)
class WeeklyPlan:
    """目标自然周的完整清单；``conflict`` 非空表示本版无解。"""

    target_monday: int
    forecast: WeeklyForecast | None
    days: tuple[PlanDay, ...]
    shift: float | None
    objective: float | None
    conflict: str | None
    complete_weeks: tuple[WeekPoint, ...]
    minima: int
    retained: bool = False
    daily_order: int = 2

    @property
    def target_sunday(self) -> int:
        return self.target_monday + 6

    @property
    def solvable(self) -> bool:
        return self.conflict is None and self.forecast is not None and all(
            day.forecast is not None for day in self.days
        )

    @property
    def weekly_mean(self) -> float | None:
        return self.forecast.mean if self.forecast is not None else None


def monday_of(day: int) -> int:
    return day - date.fromordinal(day).weekday()


def target_monday_for(last: int) -> int:
    """末次实测所在自然周之后的一周周一（周日发出的「下周」）。"""

    return monday_of(last) + 7


def weekly_minimum(order: int) -> int:
    """周模型训练下限：至少 4 个周变化，且每个系数至少两个样本。"""

    return max(WEEKLY_MINIMUM_BASE, 2 * (order + 1))


def complete_week_points(readings: dict[int, float]) -> list[WeekPoint]:
    """只保留周一至周日七天都有实测的自然周。"""

    buckets: dict[int, dict[int, float]] = {}
    for day, value in readings.items():
        buckets.setdefault(monday_of(day), {})[day] = value

    points = []
    for monday, days in sorted(buckets.items()):
        if all(monday + offset in days for offset in range(7)):
            points.append(WeekPoint(monday, mean(days[monday + offset] for offset in range(7))))
    return points


def weekly_training_pairs(points: list[WeekPoint], order: int) -> list[TrainingPair]:
    """周序列上的差分训练样本。

    ``points`` 只含测齐七天的自然周，按日期排序；相邻两个完整周之间若隔着
    不完整的周，其周变化仍按完整周序列计算，未测齐的周不进入周均序列。
    """

    pairs = []
    for index in range(order + 1, len(points)):
        lags = tuple(
            points[index - lag].value - points[index - lag - 1].value
            for lag in range(1, order + 1)
        )
        pairs.append(TrainingPair(points[index].monday, lags, points[index].value - points[index - 1].value))
    return pairs


def forecast_weekly_mean(
    readings: dict[int, float], order: int, target_monday: int
) -> tuple[WeeklyForecast | None, str | None]:
    """只用测齐七天的自然周拟合周差分模型，并递推到目标周。"""

    points = complete_week_points(readings)
    minimum = weekly_minimum(order)
    pairs = weekly_training_pairs(points, order)
    if len(points) < order + 1:
        return None, (
            f"测齐七天的自然周不足，周差分 AR({order}) 需要至少 {order + 1} 个完整周；"
            "当前没有可用的周均序列。"
        )
    if len(pairs) < minimum:
        return None, (
            f"测齐七天的自然周仅有 {len(pairs)} 个可用周变化，"
            f"周差分 AR({order}) 至少需要 {minimum} 个；请降低周滞后阶数或补齐整周实测。"
        )
    if (target_monday - points[-1].monday) % 7 != 0:
        return None, "目标周与完整周序列不在同一自然周节奏上。"

    steps = (target_monday - points[-1].monday) // 7
    if steps < 1:
        return None, "目标周不晚于最近一个完整周，无法生成下周清单。"

    model = fit_difference_ar(pairs, order)
    anchor = points[-1].value
    lags = tuple(
        points[-1 - lag].value - points[-2 - lag].value for lag in range(order)
    )
    path = []
    for step in range(1, steps + 1):
        prediction = predict_level(model, anchor, lags)
        path.append((points[-1].monday + 7 * step, prediction.raw_humidity, prediction.humidity))
        anchor = prediction.humidity
        lags = (prediction.applied_change, *lags[:-1])

    final = path[-1]
    return WeeklyForecast(
        target_monday=target_monday,
        raw_mean=final[1],
        mean=final[2],
        boundary="触发下界" if final[1] < 0 else "触发上界" if final[1] > 100 else "未触发",
        model=model,
        sample_count=len(pairs),
        steps=steps,
        points=tuple(points),
        path=tuple(path),
    ), None


def _clamp(value: float) -> float:
    return max(0.0, min(100.0, value))


def allocate_daily(
    restored: list[float], weekly_mean: float, claimed: dict[int, float]
) -> tuple[Allocation | None, str | None]:
    """在 0–100 与七天均值约束下，最小化与日模型还原值的平方偏差和。

    无领用日期时最优解是统一平移后限幅 ``x[i] = clip(restored[i] + λ)``；
    有领用日期时领用值固定，其余日期共用同一个调整值。λ 由七天均值约束唯一
    确定，因此得到的就是平方偏差和最小的一组。
    """

    count = len(restored)
    total = count * weekly_mean
    fixed = sum(claimed.values())
    free = [index for index in range(count) if index not in claimed]
    free_capacity = 100.0 * len(free)

    if total < fixed - EXACT_TOLERANCE:
        return None, (
            f"领用合计 {fixed:.3f}%RH 已超过周预报合计 {total:.3f}%RH，剩余日期即使取 0 也无法补足。"
        )
    if total > fixed + free_capacity + EXACT_TOLERANCE:
        return None, (
            f"领用合计 {fixed:.3f}%RH 后，剩余 {len(free)} 天即使全部取 100%RH "
            f"也达不到周预报合计 {total:.3f}%RH。"
        )

    if not free:
        if abs(total - fixed) > SUM_TOLERANCE:
            return None, "七天均已被领用，领用合计与周预报合计不一致。"
        values = [claimed[index] for index in range(count)]
        objective = sum((values[index] - restored[index]) ** 2 for index in range(count))
        return Allocation(tuple(values), 0.0, objective), None

    target = total - fixed
    scale = max([abs(restored[index]) for index in free], default=0.0)
    low, high = -scale - 101.0, scale + 101.0
    for _ in range(200):
        middle = (low + high) / 2
        if sum(_clamp(restored[index] + middle) for index in free) < target:
            low = middle
        else:
            high = middle
    shift = (low + high) / 2

    values: list[float | None] = [None] * count
    for index, value in claimed.items():
        values[index] = value
    for index in free:
        values[index] = _clamp(restored[index] + shift)

    residual = total - sum(value for value in values if value is not None)
    if abs(residual) > SUM_TOLERANCE:
        movable = [index for index in free if 0.0 < values[index] < 100.0]
        if not movable:
            return None, "周预报合计落在可行边界上，无法精确分配到七天。"
        share = residual / len(movable)
        for index in movable:
            values[index] = _clamp(values[index] + share)

    final = [float(value) for value in values]
    if abs(sum(final) - total) > SUM_TOLERANCE:
        return None, "日预报分配后七天均值与周预报不一致。"
    objective = sum((final[index] - restored[index]) ** 2 for index in range(count))
    return Allocation(tuple(final), shift, objective), None


def _normalize_claims(
    claims: dict[int | str, float] | None, target_monday: int
) -> tuple[dict[int, float], str | None]:
    normalized: dict[int, float] = {}
    if not claims:
        return normalized, None
    for key, value in claims.items():
        if isinstance(key, str):
            try:
                day = date.fromisoformat(key.strip()).toordinal()
            except ValueError:
                return {}, f"领用日期 {key} 不是有效的 YYYY-MM-DD。"
        elif isinstance(key, int):
            day = key
        else:
            return {}, f"领用日期 {key!r} 格式无效。"

        if not target_monday <= day <= target_monday + 6:
            return {}, f"领用日期 {date.fromordinal(day).isoformat()} 不在目标自然周内。"
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
            return {}, f"领用值 {value!r} 须为有限数值。"
        if not 0 <= float(value) <= 100:
            return {}, f"领用值 {value} 不在 0–100%RH 之间。"
        normalized[day] = float(value)
    return normalized, None


def _empty_days(target_monday: int, status: str, action: str) -> tuple[PlanDay, ...]:
    return tuple(
        PlanDay(
            day=target_monday + offset,
            restored=None,
            adjustment=None,
            forecast=None,
            applied_change=None,
            claimed=False,
            claimed_value=None,
            boundary=None,
            status=status,
            action=action,
        )
        for offset in range(7)
    )


def build_weekly_plan(
    readings: dict[int, float],
    weekly_order: int,
    threshold: int = 65,
    claims: dict[int | str, float] | None = None,
    daily_order: int = 2,
) -> WeeklyPlan:
    """生成目标自然周的周均预报与七天分配。

    周模型用 ``weekly_order`` 阶周差分；日模型的还原值用 ``daily_order`` 阶
    日差分。遇到无解时返回 ``conflict`` 非空、``days`` 为占位行的清单，由调用
    方决定是否保留旧清单。
    """

    complete = tuple(complete_week_points(readings))
    minimum = weekly_minimum(weekly_order)
    if not readings:
        target = 0
        return WeeklyPlan(target, None, (), None, None, "台账没有可用的实测记录。", complete, minimum, daily_order=daily_order)

    last = max(readings)
    target = target_monday_for(last)
    if target + 6 > date.max.toordinal():
        return WeeklyPlan(target, None, _empty_days(target, "无解", "目标周超出可表示的日期上限。"),
                          None, None, "目标周超出可表示的日期上限。", complete, minimum, daily_order=daily_order)

    normalized_claims, claim_error = _normalize_claims(claims, target)
    forecast, reason = forecast_weekly_mean(readings, weekly_order, target)
    if forecast is None:
        return WeeklyPlan(target, None, _empty_days(target, "无解", reason or "周模型无解。"),
                          None, None, reason or "周模型无解。", complete, minimum, daily_order=daily_order)
    if claim_error:
        return WeeklyPlan(target, forecast, _empty_days(target, "冲突", claim_error),
                          None, None, claim_error, complete, minimum, daily_order=daily_order)

    daily_pairs = training_pairs(readings, daily_order)
    if len(daily_pairs) < 1:
        message = "日模型缺少可用训练样本，无法给出目标周的还原值。"
        return WeeklyPlan(target, forecast, _empty_days(target, "无解", message),
                          None, None, message, complete, minimum, daily_order=daily_order)

    daily_model = fit_difference_ar(daily_pairs, daily_order)
    horizon = target + 6 - last
    future = forecast_future(readings, daily_model, last, daily_order, horizon)
    by_day = {item.day: item for item in future}
    target_days = [target + offset for offset in range(7)]
    if any(by_day[day].prediction is None for day in target_days):
        message = f"末段缺少连续 {daily_order + 1} 天实测，日模型无法锚定目标周，周清单暂缺。"
        return WeeklyPlan(target, forecast, _empty_days(target, "无解", message),
                          None, None, message, complete, minimum, daily_order=daily_order)

    restored = [by_day[day].prediction.raw_humidity for day in target_days]
    offset_claims = {day - target: value for day, value in normalized_claims.items()}
    allocation, allocation_error = allocate_daily(restored, forecast.mean, offset_claims)
    if allocation is None:
        return WeeklyPlan(target, forecast, _empty_days(target, "冲突", allocation_error or ""),
                          None, None, allocation_error or "周均约束无解。", complete, minimum, daily_order=daily_order)

    previous_level = by_day[target - 1].prediction.humidity if target - 1 in by_day else None
    if previous_level is None:
        previous_level = readings.get(target - 1)

    days = []
    for offset, day in enumerate(target_days):
        value = allocation.values[offset]
        restored_value = restored[offset]
        claimed = day in normalized_claims
        boundary = "触发下界" if restored_value < 0 else "触发上界" if restored_value > 100 else "未触发"
        if claimed:
            status = "已领用"
            action = "按领用值安排实测"
        elif boundary != "未触发":
            status = "已预报"
            action = "优先实测，核查预测越界原因"
        elif value >= threshold:
            status = "已预报"
            action = "优先晨检"
        else:
            status = "已预报"
            action = "常规晨检"
        change = value - previous_level if previous_level is not None else None
        days.append(PlanDay(
            day=day,
            restored=restored_value,
            adjustment=value - restored_value,
            forecast=value,
            applied_change=change,
            claimed=claimed,
            claimed_value=normalized_claims.get(day),
            boundary=boundary,
            status=status,
            action=action,
        ))
        previous_level = value

    return WeeklyPlan(
        target_monday=target,
        forecast=forecast,
        days=tuple(days),
        shift=allocation.shift,
        objective=allocation.objective,
        conflict=None,
        complete_weeks=complete,
        minima=minimum,
        daily_order=daily_order,
    )


def plan_to_dict(plan: WeeklyPlan) -> dict:
    """把清单转成可入库的 JSON 结构。"""

    return {
        "target_monday": date.fromordinal(plan.target_monday).isoformat(),
        "target_sunday": date.fromordinal(plan.target_sunday).isoformat(),
        "forecast": None if plan.forecast is None else {
            "raw_mean": plan.forecast.raw_mean,
            "mean": plan.forecast.mean,
            "boundary": plan.forecast.boundary,
            "intercept": plan.forecast.model.intercept,
            "weights": list(plan.forecast.model.weights),
            "sample_count": plan.forecast.sample_count,
            "steps": plan.forecast.steps,
            "points": [
                {"monday": date.fromordinal(point.monday).isoformat(), "value": point.value}
                for point in plan.forecast.points
            ],
        },
        "days": [
            {
                "day": date.fromordinal(day.day).isoformat(),
                "restored": day.restored,
                "adjustment": day.adjustment,
                "forecast": day.forecast,
                "applied_change": day.applied_change,
                "claimed": day.claimed,
                "claimed_value": day.claimed_value,
                "boundary": day.boundary,
                "status": day.status,
                "action": day.action,
            }
            for day in plan.days
        ],
        "shift": plan.shift,
        "objective": plan.objective,
        "conflict": plan.conflict,
        "complete_weeks": [
            {"monday": date.fromordinal(point.monday).isoformat(), "value": point.value}
            for point in plan.complete_weeks
        ],
        "minima": plan.minima,
        "retained": plan.retained,
        "daily_order": plan.daily_order,
    }


def plan_from_dict(payload: dict) -> WeeklyPlan:
    """从入库的 JSON 结构还原清单，用于保留旧版或重新生成报表。"""

    forecast_payload = payload.get("forecast")
    forecast = None
    if forecast_payload:
        forecast = WeeklyForecast(
            target_monday=date.fromisoformat(payload["target_monday"]).toordinal(),
            raw_mean=forecast_payload["raw_mean"],
            mean=forecast_payload["mean"],
            boundary=forecast_payload["boundary"],
            model=DifferenceAR(forecast_payload["intercept"], tuple(forecast_payload["weights"])),
            sample_count=forecast_payload["sample_count"],
            steps=forecast_payload["steps"],
            points=tuple(
                WeekPoint(date.fromisoformat(point["monday"]).toordinal(), point["value"])
                for point in forecast_payload["points"]
            ),
            path=(),
        )
    days = tuple(
        PlanDay(
            day=date.fromisoformat(item["day"]).toordinal(),
            restored=item["restored"],
            adjustment=item["adjustment"],
            forecast=item["forecast"],
            applied_change=item["applied_change"],
            claimed=item["claimed"],
            claimed_value=item["claimed_value"],
            boundary=item["boundary"],
            status=item["status"],
            action=item["action"],
        )
        for item in payload.get("days", ())
    )
    return WeeklyPlan(
        target_monday=date.fromisoformat(payload["target_monday"]).toordinal(),
        forecast=forecast,
        days=days,
        shift=payload.get("shift"),
        objective=payload.get("objective"),
        conflict=payload.get("conflict"),
        complete_weeks=tuple(
            WeekPoint(date.fromisoformat(point["monday"]).toordinal(), point["value"])
            for point in payload.get("complete_weeks", ())
        ),
        minima=payload.get("minima", 0),
        retained=payload.get("retained", False),
        daily_order=payload.get("daily_order", 2),
    )
