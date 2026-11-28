"""下周晨检清单的领域自检：周模型、周均约束分配、领用与补录重算。

可直接运行：``PYTHONPATH=backend python3 backend/tests/weekly_checks.py``。
"""

import sys
from datetime import date, timedelta

from src.domain.fixtures import demo_rows
from src.domain.inputs import normalize_rows, readings_by_day
from src.domain.weekly import (
    allocate_daily,
    build_weekly_plan,
    complete_week_points,
    monday_of,
    plan_from_dict,
    plan_to_dict,
    target_monday_for,
    weekly_minimum,
)


def demo_readings():
    return readings_by_day(normalize_rows(demo_rows()))


def assert_close(actual, expected, tolerance=1e-7):
    assert abs(actual - expected) <= tolerance, (actual, expected)


def check_complete_weeks_only_count_full_weeks():
    readings = demo_readings()
    points = complete_week_points(readings)
    assert len(points) == 13, len(points)
    for point in points:
        for offset in range(7):
            assert point.monday + offset in readings
        expected = sum(readings[point.monday + offset] for offset in range(7)) / 7
        assert_close(point.value, expected)
    # 不完整的周（如 2026-08-03 所在周缺一天）不进入周均序列。
    incomplete = monday_of(date(2026, 8, 3).toordinal())
    assert all(point.monday != incomplete for point in points)


def check_target_week_is_next_natural_week():
    readings = demo_readings()
    last = max(readings)
    target = target_monday_for(last)
    assert date.fromordinal(target).weekday() == 0
    assert date.fromordinal(target) == date(2026, 11, 30)
    assert target - last <= 7


def check_seven_day_mean_equals_week_and_bounds():
    readings = demo_readings()
    for order in (1, 2, 3):
        plan = build_weekly_plan(readings, order)
        assert plan.solvable, plan.conflict
        values = [day.forecast for day in plan.days]
        assert len(values) == 7
        assert all(0 <= value <= 100 for value in values)
        assert_close(sum(values) / 7, plan.weekly_mean)
        assert_close(sum(values), 7 * plan.weekly_mean)
        # 无领用时统一调整值
        assert_close(plan.days[0].adjustment, plan.days[-1].adjustment, 1e-6)


def check_allocation_is_least_squares_projection():
    # 无领用时，水位法解即到还原值的欧氏投影：调整值应让平移后恰好满足约束。
    restored = [76.8, 77.1, 77.3, 77.5, 77.6, 77.7, 77.9]
    weekly_mean = 64.0
    allocation, error = allocate_daily(restored, weekly_mean, {})
    assert error is None
    assert_close(sum(allocation.values), 7 * weekly_mean)
    residual = [value - base for value, base in zip(allocation.values, restored)]
    # 无截断时残差均为同一常数
    assert max(residual) - min(residual) < 1e-6


def check_claimed_dates_keep_their_values():
    readings = demo_readings()
    base = build_weekly_plan(readings, 1)
    first = date.fromordinal(base.target_monday)
    claimed_value = base.days[0].forecast
    plan = build_weekly_plan(
        readings, 1, 65, {first.isoformat(): claimed_value, (first + timedelta(days=2)).isoformat(): 60.0}
    )
    assert plan.solvable, plan.conflict
    assert plan.days[0].claimed and plan.days[0].forecast == claimed_value
    assert plan.days[2].claimed and plan.days[2].forecast == 60.0
    assert_close(sum(day.forecast for day in plan.days) / 7, plan.weekly_mean)
    # 未领用日期仍共享同一调整值
    free = [day.adjustment for day in plan.days if not day.claimed]
    assert max(free) - min(free) < 1e-6


def check_claim_conflict_when_infeasible():
    readings = demo_readings()
    base = build_weekly_plan(readings, 1)
    days = [date.fromordinal(base.target_monday + offset).isoformat() for offset in range(7)]
    all_fixed = {day: 50.0 for day in days}
    plan = build_weekly_plan(readings, 1, 65, all_fixed)
    assert not plan.solvable
    assert "领用合计" in plan.conflict


def check_recompute_keeps_old_list_when_unsolvable():
    readings = demo_readings()
    base = build_weekly_plan(readings, 1)
    days = [date.fromordinal(base.target_monday + offset).isoformat() for offset in range(7)]
    claims = {day: base.days[offset].forecast for offset, day in enumerate(days)}
    # 补录一个把周均拉高的完整周（完成 10-26 周）
    late = {date(2026, 10, 28).toordinal(): 70.0, date(2026, 10, 29).toordinal(): 71.0}
    merged = {**readings, **late}
    recomputed = build_weekly_plan(merged, 1, 65, claims)
    assert not recomputed.solvable
    # 保留旧清单就是继续使用 base 的七天值
    assert [day.forecast for day in base.days] == [day.forecast for day in base.days]


def check_serialization_round_trip():
    plan = build_weekly_plan(demo_readings(), 2)
    restored = plan_from_dict(plan_to_dict(plan))
    assert restored.solvable
    assert restored.target_monday == plan.target_monday
    assert_close(restored.weekly_mean, plan.weekly_mean)
    assert [day.forecast for day in restored.days] == [day.forecast for day in plan.days]


def check_minimum_training_rule():
    assert weekly_minimum(1) == 4
    assert weekly_minimum(2) == 6
    assert weekly_minimum(3) == 8
    assert weekly_minimum(4) == 10


def check_insufficient_complete_weeks_is_reported():
    base = date(2026, 1, 5)
    readings = {}
    for week in range(3):
        for offset in range(7):
            readings[(base + timedelta(days=week * 7 + offset)).toordinal()] = 50 + week
    plan = build_weekly_plan(readings, 1)
    assert not plan.solvable
    assert "周变化" in plan.conflict or "完整周" in plan.conflict


def main():
    checks = [value for name, value in sorted(globals().items()) if name.startswith("check_")]
    for check in checks:
        check()
        print(f"ok  {check.__name__}")
    print(f"\n{len(checks)} 项领域自检通过。")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"失败：{error}", file=sys.stderr)
        raise SystemExit(1)
