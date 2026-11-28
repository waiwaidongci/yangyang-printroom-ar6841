"""将湿度、误差、缺测和模型系数整理成可导出的晨报。"""

from datetime import date
from statistics import mean

from .evaluation import BacktestDay, ForecastDay
from .inputs import MissingRange
from .model import DifferenceAR, Prediction
from .weekly import WeeklyPlan


def iso_day(day: int) -> str:
    return date.fromordinal(day).isoformat()


def measurement(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def report_table(key: str, title: str, labels: dict[str, str], rows: list[dict]) -> dict:
    return {"key": key, "title": title, "columns": list(labels), "labels": labels, "rows": rows}


def prediction_cells(prediction: Prediction | None) -> dict:
    if prediction is None:
        return {"raw_humidity": None, "predicted_humidity": None, "boundary": None}
    return {
        "raw_humidity": measurement(prediction.raw_humidity),
        "predicted_humidity": measurement(prediction.humidity),
        "boundary": prediction.boundary,
    }


def backtest_report(backtest: list[BacktestDay], missing_days: int) -> tuple[dict, dict]:
    model_errors = []
    baseline_errors = []
    rows = []
    for result in backtest:
        model_error = baseline_error = None
        if result.prediction is not None:
            model_error = abs(result.prediction.humidity - result.actual)
            baseline_error = abs(result.persistence - result.actual)
            model_errors.append(model_error)
            baseline_errors.append(baseline_error)
        rows.append({
            "date": iso_day(result.day),
            "status": result.status,
            "fit_through": iso_day(result.day - 1) if result.prediction is not None else None,
            "training_pairs": result.sample_count,
            "actual_humidity": measurement(result.actual),
            **prediction_cells(result.prediction),
            "baseline_humidity": measurement(result.persistence),
            "absolute_error": measurement(model_error),
            "baseline_absolute_error": measurement(baseline_error),
        })

    model_mae = mean(model_errors) if model_errors else None
    baseline_mae = mean(baseline_errors) if baseline_errors else None
    improvement = baseline_mae - model_mae if model_errors else None
    metrics = {
        "回测评分天数": len(model_errors),
        "差分模型 MAE（百分点）": measurement(model_mae),
        "沿用昨日 MAE（百分点）": measurement(baseline_mae),
        "MAE 改善（百分点）": measurement(improvement),
        "台账缺测天数": missing_days,
    }
    table = report_table("rolling_backtest", "逐日一步回测", {
        "date": "目标日",
        "status": "评分状态",
        "fit_through": "拟合截止日",
        "training_pairs": "目标日前可用样本数",
        "actual_humidity": "晨检实测（%RH）",
        "raw_humidity": "还原原值（%RH）",
        "predicted_humidity": "限幅预测（%RH）",
        "boundary": "物理边界",
        "baseline_humidity": "沿用昨日（%RH）",
        "absolute_error": "模型绝对误差（百分点）",
        "baseline_absolute_error": "基线绝对误差（百分点）",
    }, rows)
    return metrics, table


def forecast_report(forecasts: list[ForecastDay], threshold: int) -> dict:
    rows = []
    for horizon, result in enumerate(forecasts, start=1):
        prediction = result.prediction
        if prediction is None:
            action = "先核对近期台账或补齐连续晨检"
        elif prediction.boundary != "未触发":
            action = "优先实测，核查预测越界原因"
        elif prediction.humidity >= threshold:
            action = "优先晨检"
        else:
            action = "常规晨检"
        rows.append({
            "date": iso_day(result.day),
            "horizon": horizon,
            "status": "待补连续台账" if prediction is None else "已预报",
            "anchor_humidity": measurement(result.anchor),
            **prediction_cells(prediction),
            "applied_change": measurement(prediction.applied_change) if prediction is not None else None,
            "action": action,
        })
    return report_table("future_checks", "未来晨检清单", {
        "date": "晨检日期",
        "horizon": "距末次实测（日）",
        "status": "预报状态",
        "anchor_humidity": "前一日锚值（%RH）",
        "raw_humidity": "还原原值（%RH）",
        "predicted_humidity": "限幅预报（%RH）",
        "boundary": "物理边界",
        "applied_change": "向后递推的差分（百分点）",
        "action": "交班安排",
    }, rows)


def gaps_report(gaps: list[MissingRange], last: int, order: int, first_backtest: int) -> dict:
    rows = []
    for gap in reversed(gaps):
        if gap.last >= last - order:
            priority = "影响本次预报"
        elif gap.last >= first_backtest - order - 1:
            priority = "影响近期回测"
        else:
            priority = "历史台账留档"
        rows.append({
            "from_date": iso_day(gap.first),
            "through_date": iso_day(gap.last),
            "days": gap.days,
            "priority": priority,
            "action": "核对当日留存的同口径读数，确认没有记录时保留缺测。",
        })
    return report_table("missing_periods", "缺测回查清单", {
        "from_date": "缺测起日",
        "through_date": "缺测止日",
        "days": "缺测天数",
        "priority": "回查优先级",
        "action": "回查办法",
    }, rows)


def model_report(model: DifferenceAR, last: int, pair_count: int) -> dict:
    terms = ["截距", *(f"滞后 {lag} 日差分" for lag in range(1, len(model.weights) + 1))]
    rows = [
        {"term": term, "coefficient": round(coefficient, 6), "training_pairs": pair_count, "fit_through": iso_day(last)}
        for term, coefficient in zip(terms, (model.intercept, *model.weights), strict=True)
    ]
    return report_table("model_terms", "未来预报模型系数", {
        "term": "模型项",
        "coefficient": "系数",
        "training_pairs": "有效训练样本数",
        "fit_through": "拟合截止日",
    }, rows)


def weekly_plan_report(plan: WeeklyPlan) -> dict:
    """目标自然周的周均预报与七天交班清单。"""

    forecast = plan.forecast
    points = plan.complete_weeks
    first = iso_day(points[0].monday) if points else None
    last = iso_day(points[-1].monday) if points else None
    if forecast is None:
        mean_text = "无解"
        order_text = "未知"
        samples = 0
    else:
        mean_text = f"{forecast.mean:.3f}"
        order_text = str(len(forecast.model.weights))
        samples = forecast.sample_count
    if plan.days:
        window = f"目标自然周 {iso_day(plan.target_monday)} 至 {iso_day(plan.target_sunday)}，"
    else:
        window = "目标自然周暂无法确定，"
    summary = (
        f"{window}周均预报 {mean_text}%RH；完整周 {len(points)} 个"
        + (f"（{first} 至 {last}）" if first else "")
        + f"，周差分 AR({order_text}) 训练样本 {samples} 个。"
    )
    if plan.conflict:
        summary += f"本版无解：{plan.conflict}"
    if plan.retained:
        summary += "（已保留上一版清单。）"

    rows = []
    for item in plan.days:
        rows.append({
            "date": iso_day(item.day),
            "weekday": item.weekday,
            "status": item.status,
            "restored_humidity": measurement(item.restored),
            "adjustment": measurement(item.adjustment),
            "forecast_humidity": measurement(item.forecast),
            "boundary": item.boundary,
            "applied_change": measurement(item.applied_change),
            "claimed_humidity": measurement(item.claimed_value),
            "action": item.action,
        })

    table = report_table("weekly_plan", "下周晨检清单（周均约束）", {
        "date": "晨检日期",
        "weekday": "星期",
        "status": "预报状态",
        "restored_humidity": "日模型还原值（%RH）",
        "adjustment": "周均调整值（百分点）",
        "forecast_humidity": "日预报（%RH）",
        "boundary": "物理边界",
        "applied_change": "相对前一日变化（百分点）",
        "claimed_humidity": "领用值（%RH）",
        "action": "交班安排",
    }, rows)

    mean_row = {
        "target_monday": iso_day(plan.target_monday) if plan.days else None,
        "target_sunday": iso_day(plan.target_sunday) if plan.days else None,
        "weekly_raw_mean": measurement(forecast.raw_mean) if forecast else None,
        "weekly_mean": measurement(forecast.mean) if forecast else None,
        "weekly_boundary": forecast.boundary if forecast else None,
        "weekly_samples": forecast.sample_count if forecast else 0,
        "weekly_order": len(forecast.model.weights) if forecast else None,
        "weekly_steps": forecast.steps if forecast else None,
        "complete_weeks": len(points),
        "minimum_pairs": plan.minima,
        "shift": measurement(plan.shift),
        "objective": measurement(plan.objective),
        "week_sum": measurement(sum(day.forecast for day in plan.days if day.forecast is not None))
        if plan.solvable else None,
        "status": "无解" if plan.conflict else "已预报",
        "note": plan.conflict or "七天均值严格等于周预报。",
    }
    mean_table = report_table("weekly_mean", "下周周均预报", {
        "target_monday": "目标周周一",
        "target_sunday": "目标周周日",
        "weekly_raw_mean": "周均还原原值（%RH）",
        "weekly_mean": "周均限幅预报（%RH）",
        "weekly_boundary": "物理边界",
        "weekly_samples": "周训练样本数",
        "weekly_order": "周滞后阶数",
        "weekly_steps": "自完整周递推步数",
        "complete_weeks": "测齐七天的自然周数",
        "minimum_pairs": "周训练样本下限",
        "shift": "统一调整值（百分点）",
        "objective": "平方偏差和",
        "week_sum": "七天预报合计（%RH）",
        "status": "清单状态",
        "note": "说明",
    }, [mean_row])
    return mean_table, table


def weekly_pending_report(plan: WeeklyPlan) -> dict:
    """待领用的目标周日列表，供开门班按日期取用。"""

    rows = []
    for item in plan.days:
        if item.claimed:
            continue
        rows.append({
            "date": iso_day(item.day),
            "weekday": item.weekday,
            "forecast_humidity": measurement(item.forecast),
            "status": item.status,
            "action": item.action,
        })
    return report_table("weekly_pending", "待领用日期", {
        "date": "晨检日期",
        "weekday": "星期",
        "forecast_humidity": "日预报（%RH）",
        "status": "预报状态",
        "action": "建议安排",
    }, rows)
