from sqlalchemy import JSON, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class WeeklyChecklist(Base):
    """一次「下周晨检清单」的定稿快照。

    ``plan`` 保存完整的七天清单；``claims`` 保存开门班已领用的日期及其领用
    时的预报值（领走后不再改动）。``revision`` 是业务版本号，只在清单内容
    （七天分配、领用集合、补录结果）变化时自增；复核只记录复核的是哪一版，
    不自增版本，便于核对复核是否落后于当前清单。``lock_version`` 是数据库
    乐观锁计数，任何写入都自增，用来把并发的领用与复核排成先后。
    """

    __tablename__ = 'weekly_checklists'

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey('datasets.id'), index=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    updated_at: Mapped[str] = mapped_column(String(32))
    target_monday: Mapped[str] = mapped_column(String(10), index=True)
    settings: Mapped[dict] = mapped_column(JSON)
    revision: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    lock_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    status: Mapped[str] = mapped_column(String(16), index=True)
    plan: Mapped[dict] = mapped_column(JSON)
    claims: Mapped[dict] = mapped_column(JSON, default=dict)
    late_records: Mapped[list] = mapped_column(JSON, default=list)
    conflict: Mapped[str | None] = mapped_column(Text, nullable=True)
    retained_from: Mapped[int | None] = mapped_column(Integer, nullable=True)
    weekly_mean: Mapped[float | None] = mapped_column(nullable=True)
    reviewed_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    decision: Mapped[str | None] = mapped_column(String(16), nullable=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer_id: Mapped[int | None] = mapped_column(ForeignKey('accounts.id'), nullable=True)
    review_created_at: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # 乐观锁：每次 UPDATE 都带 ``WHERE lock_version = 旧值``，零行即说明有人
    # 先办，后办方收到 StaleDataError 并按先办结果重新核对。
    __mapper_args__ = {'version_id_col': lock_version}
