"""下周晨检清单的生成、领用、补录重算与复核排期。

并发口径：清单带业务版本 ``revision`` 与数据库乐观锁 ``lock_version``。
领用、补录重算、复核都必须提交自己看到的 ``expected_revision``；只要有人先办，
``lock_version`` 变化会让后办的写入在提交时失败并返回 409，后办方须先按先办
结果刷新核对再放行。清单内容（七天分配、领用集合、补录结果）变化时
``revision`` 自增，并使先前的复核失效。
"""

from datetime import date
from math import isfinite

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm.exc import StaleDataError

from src.domain.inputs import normalize_rows, readings_by_day
from src.domain.reporting import weekly_pending_report, weekly_plan_report
from src.domain.spec import normalize_weekly_settings
from src.domain.weekly import WeeklyPlan, build_weekly_plan, plan_from_dict, plan_to_dict
from src.models.weekly import WeeklyChecklist
from src.services.catalog import get_dataset
from src.utils.time import utc_stamp


STATUS_DRAFT = 'draft'
STATUS_REVIEWED = 'reviewed'


def weekly_plan_metrics(plan: WeeklyPlan) -> dict:
    return {
        '目标周周一': date.fromordinal(plan.target_monday).isoformat() if plan.days else None,
        '目标周周日': date.fromordinal(plan.target_sunday).isoformat() if plan.days else None,
        '周均预报（%RH）': plan.weekly_mean,
        '完整自然周数': len(plan.complete_weeks),
        '周训练样本数': plan.forecast.sample_count if plan.forecast else 0,
        '统一调整值（百分点）': plan.shift,
        '平方偏差和': plan.objective,
    }


def _plan_payload(plan: WeeklyPlan) -> dict:
    payload = plan_to_dict(plan)
    payload['report'] = weekly_plan_metrics(plan)
    return payload


def _load_plan(checklist: WeeklyChecklist) -> WeeklyPlan:
    return plan_from_dict(checklist.plan)


def _checklist_info(checklist: WeeklyChecklist) -> dict:
    return {
        'id': checklist.id,
        'dataset_id': checklist.dataset_id,
        'created_at': checklist.created_at,
        'updated_at': checklist.updated_at,
        'target_monday': checklist.target_monday,
        'settings': checklist.settings,
        'revision': checklist.revision,
        'status': checklist.status,
        'weekly_mean': checklist.weekly_mean,
        'conflict': checklist.conflict,
        'retained_from': checklist.retained_from,
        'claims': checklist.claims,
        'late_records': checklist.late_records,
        'decision': checklist.decision,
        'review_note': checklist.review_note,
        'reviewed_revision': checklist.reviewed_revision,
        'review_created_at': checklist.review_created_at,
    }


def _detail(checklist: WeeklyChecklist) -> dict:
    plan = _load_plan(checklist)
    mean_table, plan_table = weekly_plan_report(plan)
    return {
        **_checklist_info(checklist),
        'metrics': weekly_plan_metrics(plan),
        'tables': [mean_table, plan_table, weekly_pending_report(plan)],
        'plan': plan_to_dict(plan),
    }


def create_checklist(session, payload, actor):
    """为台账末次实测之后的下一自然周生成晨检清单。"""

    dataset = get_dataset(session, payload.dataset_id)
    settings = normalize_weekly_settings(payload.settings)
    readings = readings_by_day(normalize_rows(dataset.rows))
    if not readings:
        raise ValueError('台账没有可用的实测记录，无法生成下周清单。')
    plan = build_weekly_plan(
        readings,
        settings['weekly_lag_order'],
        settings['wet_threshold'],
        daily_order=settings['lag_order'],
    )
    if plan.conflict:
        raise ValueError(f"下周清单无解：{plan.conflict}")

    stamp = utc_stamp()
    checklist = WeeklyChecklist(
        dataset_id=dataset.id,
        created_by=actor.id,
        created_at=stamp,
        updated_at=stamp,
        target_monday=date.fromordinal(plan.target_monday).isoformat(),
        settings=settings,
        revision=1,
        status=STATUS_DRAFT,
        plan=_plan_payload(plan),
        claims={},
        late_records=[],
        conflict=None,
        retained_from=None,
        weekly_mean=plan.weekly_mean,
    )
    session.add(checklist)
    session.commit()
    return _detail(checklist)


def list_checklists(session, actor):
    statement = select(WeeklyChecklist).order_by(WeeklyChecklist.id.desc()).limit(100)
    return [_checklist_info(item) for item in session.scalars(statement)]


def get_checklist(session, checklist_id):
    checklist = session.get(WeeklyChecklist, checklist_id)
    if checklist is None:
        raise LookupError('找不到晨检清单')
    return checklist


def _commit(session):
    try:
        session.commit()
    except StaleDataError:
        session.rollback()
        raise HTTPException(409, '清单已被其他操作更新，请刷新后按最新版本核对再提交。') from None


def _require_revision(checklist: WeeklyChecklist, expected: int) -> None:
    if checklist.revision != expected:
        raise HTTPException(
            409,
            f"清单已更新到第 {checklist.revision} 版，你提交的是第 {expected} 版；"
            "请先按先办结果核对再提交。",
        )


def _bump(checklist: WeeklyChecklist) -> None:
    """清单内容发生变化：业务版本自增，先前复核作废。"""

    checklist.revision += 1
    _reset_review(checklist)
    checklist.updated_at = utc_stamp()


def _claim_values(plan: WeeklyPlan, requested: list[str]) -> dict[str, float]:
    index = {date.fromordinal(day.day).isoformat(): day for day in plan.days}
    values: dict[str, float] = {}
    for text in requested:
        try:
            day = date.fromisoformat(text)
        except ValueError:
            raise ValueError(f'领用日期 {text} 不是有效的 YYYY-MM-DD。') from None
        item = index.get(day.isoformat())
        if item is None:
            raise ValueError(f'领用日期 {text} 不在本周清单内。')
        if item.forecast is None:
            raise ValueError(f'领用日期 {text} 没有可领用的预报值。')
        if text in values:
            raise ValueError(f'领用日期 {text} 重复提交。')
        values[date.fromordinal(item.day).isoformat()] = item.forecast
    return values


def _readings_with_late(session, checklist: WeeklyChecklist) -> dict[int, float]:
    dataset = get_dataset(session, checklist.dataset_id)
    rows = [*dataset.rows, *(checklist.late_records or ())]
    return readings_by_day(normalize_rows(rows))


def claim_dates(session, checklist_id, payload, actor):
    """领用部分日期；领走的预报值照旧，后续重算不再改动这些日期。

    若清单已复核后才领用，按先办的复核结果核对：领用值取自当前版本，领用
    成功后其余日期会重新分配，因此本次领用作废原复核，回到待复核状态再放行。
    """

    checklist = get_checklist(session, checklist_id)
    _require_revision(checklist, payload.expected_revision)
    if checklist.conflict:
        raise HTTPException(409, f"清单处于冲突状态，暂不能领用：{checklist.conflict}")

    plan = _load_plan(checklist)
    if not plan.solvable:
        raise HTTPException(409, f"当前清单无解，不能领用：{checklist.conflict or '清单暂缺'}")

    values = _claim_values(plan, payload.dates)
    already = [day for day in values if day in checklist.claims]
    if already:
        raise HTTPException(409, f"以下日期已领用，不能重复领用：{', '.join(sorted(already))}")

    merged = {**checklist.claims, **values}
    readings = _readings_with_late(session, checklist)
    recomputed = build_weekly_plan(
        readings,
        checklist.settings['weekly_lag_order'],
        checklist.settings['wet_threshold'],
        merged,
        daily_order=checklist.settings.get('lag_order', 2),
    )
    if not recomputed.solvable:
        raise HTTPException(409, f"领用后周均约束无解，已拒绝本次领用：{recomputed.conflict}")

    checklist.claims = merged
    checklist.plan = _plan_payload(recomputed)
    checklist.weekly_mean = recomputed.weekly_mean
    checklist.conflict = None
    # 领用改变了未领用日期的分配，业务版本自增，原复核作废。
    _bump(checklist)
    _commit(session)
    return _detail(checklist)


def submit_late_records(session, checklist_id, payload, actor):
    """补录晚到的历史实测；重算无解时保留旧清单并标冲突。"""

    checklist = get_checklist(session, checklist_id)
    _require_revision(checklist, payload.expected_revision)

    existing = {row['date'] for row in checklist.late_records or ()}
    incoming = []
    seen = set()
    for record in payload.records:
        try:
            day = date.fromisoformat(record.date)
        except ValueError:
            raise ValueError(f'补录日期 {record.date} 不是有效的 YYYY-MM-DD。') from None
        if day.isoformat() in existing or day.isoformat() in seen:
            raise ValueError(f'补录日期 {record.date} 已存在，不能重复补录。')
        if record.reading_type != '同口径补测':
            raise ValueError('补录记录口径须为「同口径补测」。')
        if not isfinite(record.humidity_pct) or not 0 <= record.humidity_pct <= 100:
            raise ValueError(f'补录日期 {record.date} 的相对湿度须在 0–100%RH 之间。')
        seen.add(day.isoformat())
        incoming.append({
            'id': f'LATE-{day:%Y%m%d}',
            'date': day.isoformat(),
            'humidity_pct': round(record.humidity_pct, 4),
            'reading_type': '同口径补测',
        })

    merged_records = [*(checklist.late_records or ()), *incoming]
    dataset = get_dataset(session, checklist.dataset_id)
    readings = readings_by_day(normalize_rows([*dataset.rows, *merged_records]))
    previous = _load_plan(checklist)
    previous_revision = checklist.revision
    recomputed = build_weekly_plan(
        readings,
        checklist.settings['weekly_lag_order'],
        checklist.settings['wet_threshold'],
        checklist.claims,
        daily_order=checklist.settings.get('lag_order', 2),
    )

    conflict = None
    if not recomputed.solvable:
        conflict = recomputed.conflict or '补录后重算无解。'
        # 无解就留旧清单：不动 checklist.plan，只记录冲突原因与新补录。
        if previous.solvable:
            checklist.conflict = f'补录后重算无解，已保留第 {previous_revision} 版清单：{conflict}'
            checklist.retained_from = previous_revision
        else:
            checklist.conflict = conflict
            checklist.retained_from = None
    else:
        checklist.plan = _plan_payload(recomputed)
        checklist.weekly_mean = recomputed.weekly_mean
        checklist.conflict = None
        checklist.retained_from = None

    checklist.late_records = merged_records
    checklist.updated_at = utc_stamp()
    # 补录改变了周均序列与七天分配（或产生冲突），业务版本自增，原复核作废。
    _bump(checklist)
    _commit(session)
    return {
        'checklist': _detail(checklist),
        'conflict': conflict,
        'retained': conflict is not None,
    }


def _reset_review(checklist: WeeklyChecklist) -> None:
    checklist.status = STATUS_DRAFT
    checklist.decision = None
    checklist.review_note = None
    checklist.reviewed_revision = None
    checklist.reviewer_id = None
    checklist.review_created_at = None


def review_checklist(session, checklist_id, payload, actor):
    """复核当前版本清单；若期间有人领用，须按先办结果核对再放行。

    复核也推进业务版本，这样与领用「同时提交」时，无论哪一方先落库，后办的
    一方 ``expected_revision`` 都会过期而收到 409，必须先按先办结果刷新核对。
    """

    checklist = get_checklist(session, checklist_id)
    _require_revision(checklist, payload.expected_revision)
    if checklist.status != STATUS_DRAFT:
        raise HTTPException(409, '该版本清单已复核')

    checklist.revision += 1
    checklist.status = STATUS_REVIEWED
    checklist.decision = payload.decision
    checklist.review_note = payload.note
    checklist.reviewed_revision = checklist.revision
    checklist.reviewer_id = actor.id
    checklist.review_created_at = utc_stamp()
    checklist.updated_at = utc_stamp()
    _commit(session)
    return _checklist_info(checklist)


def export_table(session, checklist_id, key, actor):
    """导出已复核清单的业务表；未复核前只能查看，不能导出正式 CSV。"""

    checklist = get_checklist(session, checklist_id)
    if checklist.status != STATUS_REVIEWED or checklist.decision != 'approved':
        raise HTTPException(409, '复核通过后可下载正式 CSV')
    if checklist.conflict:
        raise HTTPException(409, f"清单存在冲突，不能导出正式 CSV：{checklist.conflict}")
    plan = _load_plan(checklist)
    mean_table, plan_table = weekly_plan_report(plan)
    for table in (mean_table, plan_table, weekly_pending_report(plan)):
        if table['key'] == key:
            if checklist.reviewed_revision != checklist.revision:
                raise HTTPException(409, '清单已更新，复核版本落后，请重新复核后再导出')
            return table
    raise LookupError('找不到结果表')
