"""Asynchronous report query and CSV export worker."""

import threading
from typing import Any, Callable, Optional

from application.services.models import ServiceResult
from application.services.report_service import ReportService


class ReportWorker:
    """Chạy truy vấn báo cáo / xuất CSV trên luồng nền để không treo UI."""

    def __init__(self, report_service: ReportService):
        self._svc = report_service
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()

    def run_query_async(
        self,
        callback: Callable[[ServiceResult[Any]], None],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
        page: int = 1,
        page_size: int = 200,
    ) -> threading.Thread:
        def _task():
            res = self._svc.query_attendance(
                start_date=start_date,
                end_date=end_date,
                search=search,
                page=page,
                page_size=page_size,
            )
            callback(res)

        t = threading.Thread(target=_task, daemon=True, name="ReportQueryWorker")
        with self._lock:
            self._threads = [x for x in self._threads if x.is_alive()]
            self._threads.append(t)
        t.start()
        return t

    def run_export_async(
        self,
        output_path: str,
        callback: Callable[[ServiceResult[int]], None],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
    ) -> threading.Thread:
        def _task():
            res = self._svc.export_csv(
                output_path=output_path,
                start_date=start_date,
                end_date=end_date,
                search=search,
            )
            callback(res)

        t = threading.Thread(target=_task, daemon=True, name="ReportExportWorker")
        with self._lock:
            self._threads = [x for x in self._threads if x.is_alive()]
            self._threads.append(t)
        t.start()
        return t

    def wait_all(self, timeout: float = 5.0) -> bool:
        with self._lock:
            threads = list(self._threads)
        all_done = True
        for t in threads:
            t.join(timeout=timeout)
            if t.is_alive():
                all_done = False
        return all_done
