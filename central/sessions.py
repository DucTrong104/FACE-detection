"""
Quy tắc gộp chấm công liên máy (hàm thuần, không phụ thuộc database).

Phiên làm việc luôn được tính lại từ TOÀN BỘ sự kiện của một nhân viên, sắp theo giờ xảy ra.
Nhờ vậy kết quả không phụ thuộc máy nào gửi trước, gửi trễ bao lâu hay gửi lại mấy lần.

  - check-in khi đang có phiên mở           → DUPLICATE (giữ lần sớm nhất)
  - check-in khi phiên mở đã quá MAX_SHIFT   → phiên cũ AUTO_CLOSED (0 giờ), mở phiên mới
  - check-out ở bất kỳ máy nào               → đóng phiên đang mở
  - check-out lần hai (hai máy cùng offline)  → DUPLICATE_CHECK_OUT (giữ lần sớm nhất)
  - check-out không có phiên nào             → ORPHAN_CHECK_OUT
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Tuple

TZ_VN = timezone(timedelta(hours=7))

OPEN, CLOSED, AUTO_CLOSED, DUPLICATE = "OPEN", "CLOSED", "AUTO_CLOSED", "DUPLICATE"


@dataclass(frozen=True)
class Event:
    event_id: str
    event_type: str
    occurred_at: datetime
    device_id: str


@dataclass
class Session:
    session_uid: str
    check_in: datetime
    in_device: str
    status: str = OPEN
    check_out: Optional[datetime] = None
    out_device: Optional[str] = None
    work_seconds: int = 0

    @property
    def work_date(self):
        return self.check_in.astimezone(TZ_VN).date()

    def is_stale(self, now: datetime, max_shift: timedelta) -> bool:
        return now.astimezone(TZ_VN).date() != self.work_date and now - self.check_in > max_shift


def build_sessions(events: Iterable[Event], max_shift: timedelta) -> Tuple[List[Session], Dict[str, str]]:
    """Trả về (danh sách phiên, kết luận cho từng event_id)."""
    ordered = sorted(events, key=lambda e: (e.occurred_at, e.event_type != "check_in", e.event_id))
    sessions: List[Session] = []
    outcomes: Dict[str, str] = {}
    current: Optional[Session] = None
    last_closed: Optional[Session] = None

    for ev in ordered:
        if ev.event_type == "check_in":
            if current is not None and not current.is_stale(ev.occurred_at, max_shift):
                sessions.append(Session(ev.event_id, ev.occurred_at, ev.device_id, status=DUPLICATE))
                outcomes[ev.event_id] = "DUPLICATE_CHECK_IN"
                continue
            if current is not None:
                current.status = AUTO_CLOSED
            current = Session(ev.event_id, ev.occurred_at, ev.device_id)
            sessions.append(current)
            outcomes[ev.event_id] = "OK"
            continue

        if current is not None and not current.is_stale(ev.occurred_at, max_shift):
            current.status = CLOSED
            current.check_out = ev.occurred_at
            current.out_device = ev.device_id
            current.work_seconds = int((ev.occurred_at - current.check_in).total_seconds())
            last_closed, current = current, None
            outcomes[ev.event_id] = "OK"
        elif current is None and last_closed is not None and not last_closed.is_stale(ev.occurred_at, max_shift):
            outcomes[ev.event_id] = "DUPLICATE_CHECK_OUT"
        else:
            outcomes[ev.event_id] = "ORPHAN_CHECK_OUT"
    return sessions, outcomes
