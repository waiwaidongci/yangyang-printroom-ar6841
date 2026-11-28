from fastapi import APIRouter

from fastapi.responses import Response

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.schemas.weekly import (
    ClaimCreate,
    LateRecordsCreate,
    WeeklyCreate,
    WeeklyReviewCreate,
)
from src.services import weekly
from src.utils.csv_files import write_rows

router = APIRouter(prefix='/weekly')


@router.get('')
def list_all(session: Db, actor: Actor):
    return weekly.list_checklists(session, actor)


@router.post('', status_code=201)
def create(payload: WeeklyCreate, session: Db, actor: Writer):
    return weekly.create_checklist(session, payload, actor)


@router.get('/{checklist_id}')
def detail(checklist_id: int, session: Db, actor: Actor):
    return weekly._detail(weekly.get_checklist(session, checklist_id))


@router.post('/{checklist_id}/claims', status_code=201)
def claims(checklist_id: int, payload: ClaimCreate, session: Db, actor: Actor):
    return weekly.claim_dates(session, checklist_id, payload, actor)


@router.post('/{checklist_id}/late-records', status_code=201)
def late_records(checklist_id: int, payload: LateRecordsCreate, session: Db, actor: Writer):
    return weekly.submit_late_records(session, checklist_id, payload, actor)


@router.post('/{checklist_id}/review', status_code=201)
def review(checklist_id: int, payload: WeeklyReviewCreate, session: Db, actor: Admin):
    return weekly.review_checklist(session, checklist_id, payload, actor)


@router.get('/{checklist_id}/export/{key}')
def export(checklist_id: int, key: str, session: Db, actor: Actor):
    table = weekly.export_table(session, checklist_id, key, actor)
    return Response(
        write_rows(table['columns'], table['rows']),
        media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="weekly-{checklist_id}-{table["key"]}.csv"'},
    )
