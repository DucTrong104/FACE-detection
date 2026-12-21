"""
OLPAI v1.6.0 Web Interface — FastAPI backend.

Tích hợp đầy đủ các cải tiến của v1.6.0:
  - Chuẩn hóa mã nhân viên (normalize_employee_id) & kiểm tra an toàn Windows
    (chặn CON/PRN/AUX/NUL/COM*/LPT*, ký tự đường dẫn, dấu '__' batch delimiter)
  - Kiểm tra số lượng mẫu ảnh (validate_sample_count: 1–100)
  - Đóng/mở Qdrant ngắn hạn để tránh khóa qdrant_storage/.lock khi mở camera
  - Xóa nhân viên đồng bộ (xóa vector Qdrant + dọn ảnh data/employees/<id>)
  - Tổng quan KPI, bảng chấm công GMT+7, lọc/phân trang, xuất CSV (UTF-8 BOM)
  - Điều khiển camera (Check-In, Check-Out, Auto, Visualize 512-D, Tk Dashboard)
  - Theo dõi logs/, kiến trúc pipeline, cấu hình model ONNX và changelog v1.6.0

Chạy:
    python web_server.py
    Mở trình duyệt: http://localhost:8000
"""

from __future__ import annotations

import csv
import io
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import AttendanceDB, _today_vn
from core.config import config
from core.validation import (
    normalize_employee_id,
    validate_employee_id,
    validate_full_name,
    validate_sample_count,
)

# ---------------------------------------------------------------------------
# App & Shared state
# ---------------------------------------------------------------------------

APP_VERSION = "1.6.0"

app = FastAPI(title="OLPAI v1.6.0 — Hệ thống Chấm công Khuôn mặt", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

_db = AttendanceDB(str(BASE_DIR / "data" / "attendance.db"))
_qdrant_lock = threading.Lock()
_proc_lock = threading.Lock()
_running_procs: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _with_vector_store(fn: Callable[[Any], Any]) -> tuple[bool, Any, Optional[str]]:
    """
    Mở VectorStore ngắn hạn, chạy fn(store), rồi đóng client ngay
    để không giữ khóa thư mục qdrant_storage/.lock khi chạy camera/register.
    """
    if not _qdrant_lock.acquire(timeout=2.0):
        return False, None, "Qdrant đang bận xử lý yêu cầu khác."

    store = None
    try:
        from core.vector_store import VectorStore

        store = VectorStore()
        store.initialize()
        result = fn(store)
        return True, result, None
    except Exception as exc:
        msg = str(exc)
        if "already accessed by another instance" in msg or "lock" in msg.lower():
            return False, None, "Qdrant đang được sử dụng bởi tiến trình khác (vd: Camera/Đăng ký)."
        return False, None, f"Không thể truy cập Qdrant: {msg}"
    finally:
        if store is not None and getattr(store, "_client", None) is not None:
            try:
                store._client.close()
            except Exception:
                pass
        _qdrant_lock.release()


def _cleanup_employee_images(employee_id: str) -> bool:
    """Xóa thư mục ảnh đăng ký data/employees/<id> (nếu có)."""
    emp_root = (BASE_DIR / "data" / "employees").resolve()
    target = (emp_root / employee_id).resolve()
    if emp_root in target.parents and target.exists() and target.is_dir():
        try:
            shutil.rmtree(target)
            return True
        except OSError:
            return False
    return False


def _list_model_files() -> List[Dict[str, Any]]:
    candidates = [
        Path(config.MODEL_DIR) / "models" / config.INSIGHTFACE_MODEL,
        Path(config.MODEL_DIR) / config.INSIGHTFACE_MODEL,
    ]
    model_root = next((p for p in candidates if p.exists()), None)
    if not model_root:
        return []
    return [
        {"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
        for p in sorted(model_root.glob("*.onnx"))
    ]


def _list_directory_scripts(rel_dir: str, pattern: str = "*.py") -> List[Dict[str, Any]]:
    folder = BASE_DIR / rel_dir
    if not folder.exists():
        return []
    return [
        {
            "name": p.name,
            "path": f"{rel_dir}/{p.name}",
            "size_kb": round(p.stat().st_size / 1024, 1),
        }
        for p in sorted(folder.glob(pattern))
        if not p.name.startswith("__")
    ]


def _refresh_procs_locked() -> Dict[str, Dict[str, Any]]:
    active: Dict[str, Dict[str, Any]] = {}
    for key, info in list(_running_procs.items()):
        code = info["proc"].poll()
        if code is None:
            active[key] = info
        else:
            info["exit_code"] = code
            info["status"] = "stopped"
    return active


def _serialize_proc_status() -> List[Dict[str, Any]]:
    with _proc_lock:
        _refresh_procs_locked()
        out = []
        for key, info in _running_procs.items():
            proc: subprocess.Popen = info["proc"]
            code = proc.poll()
            out.append({
                "id": key,
                "label": info["label"],
                "cmd": info["cmd_display"],
                "pid": proc.pid,
                "status": "running" if code is None else "exited",
                "exit_code": code,
                "started_at": info["started_at"],
            })
        return sorted(out, key=lambda x: x["started_at"], reverse=True)


def _start_background_script(task_id: str, label: str, args: List[str]) -> Dict[str, Any]:
    with _proc_lock:
        existing = _running_procs.get(task_id)
        if existing and existing["proc"].poll() is None:
            return {
                "ok": False,
                "message": f"Tác vụ '{label}' đang chạy (PID {existing['proc'].pid}).",
                "pid": existing["proc"].pid,
            }

        cmd = [sys.executable] + args
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if os.name == "nt" else 0,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Không thể khởi chạy '{label}': {exc}")

        _running_procs[task_id] = {
            "label": label,
            "cmd_display": " ".join(args),
            "proc": proc,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "running",
        }
        return {
            "ok": True,
            "message": f"Đã khởi chạy '{label}' (PID {proc.pid}).",
            "pid": proc.pid,
            "task_id": task_id,
        }


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class EmployeeValidateRequest(BaseModel):
    employee_id: str
    full_name: str
    samples: int = 5


class EmployeeRegisterRequest(BaseModel):
    employee_id: str
    full_name: str
    samples: int = 5


class LaunchActionRequest(BaseModel):
    action: str  # check_in | check_out | camera_auto | visualize | dashboard


# ---------------------------------------------------------------------------
# Routes — Frontend
# ---------------------------------------------------------------------------

@app.get("/")
def serve_index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy giao diện web/index.html")
    return FileResponse(str(index_path))


# ---------------------------------------------------------------------------
# Routes — Overview & System
# ---------------------------------------------------------------------------

@app.get("/api/overview")
def get_overview():
    today = _today_vn()
    stats = _db.get_dashboard_stats(today)
    total_all_records = _db.count_records()
    recent = _db.query_records(limit=8, offset=0)

    def _read_qdrant(store):
        emps = store.get_all_employees()
        return {
            "employee_count": len(emps),
            "vector_count": store.count(),
            "status": "ready",
        }

    ok, qinfo, qerr = _with_vector_store(_read_qdrant)
    if not ok:
        qinfo = {"employee_count": None, "vector_count": None, "status": "locked_or_error", "error": qerr}

    return {
        "version": APP_VERSION,
        "today": today,
        "stats": stats,
        "total_all_records": total_all_records,
        "recent_records": recent,
        "qdrant": qinfo,
        "config": {
            "model": config.INSIGHTFACE_MODEL,
            "active_provider": config.ACTIVE_PROVIDER,
            "providers": config.PROVIDERS,
            "similarity_threshold": config.SIMILARITY_THRESHOLD,
            "ambiguity_gap": config.AMBIGUITY_GAP,
            "embedding_dim": config.EMBEDDING_DIM,
            "top_k": config.TOP_K,
            "qdrant_mode": config.QDRANT_MODE,
            "qdrant_collection": config.QDRANT_COLLECTION,
            "frame_width": config.FRAME_WIDTH,
            "frame_height": config.FRAME_HEIGHT,
            "det_size": config.DET_SIZE,
            "det_thresh": config.DET_THRESH,
        },
        "models_files": _list_model_files(),
        "processes": _serialize_proc_status(),
    }


@app.get("/api/system/info")
def get_system_info():
    readme_path = BASE_DIR / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8", errors="replace") if readme_path.exists() else ""

    return {
        "version": APP_VERSION,
        "project_name": "OLPAI — Face Recognition & Automated Attendance System",
        "base_dir": str(BASE_DIR),
        "python_version": sys.version.split()[0],
        "config": {
            "INSIGHTFACE_MODEL": config.INSIGHTFACE_MODEL,
            "ACTIVE_PROVIDER": config.ACTIVE_PROVIDER,
            "PROVIDERS": config.PROVIDERS,
            "SIMILARITY_THRESHOLD": config.SIMILARITY_THRESHOLD,
            "AMBIGUITY_GAP": config.AMBIGUITY_GAP,
            "EMBEDDING_DIM": config.EMBEDDING_DIM,
            "TOP_K": config.TOP_K,
            "DET_SIZE": config.DET_SIZE,
            "DET_THRESH": config.DET_THRESH,
            "QDRANT_MODE": config.QDRANT_MODE,
            "QDRANT_COLLECTION": config.QDRANT_COLLECTION,
            "CAMERA_SOURCE": str(config.CAMERA_SOURCE),
            "FRAME_SIZE": f"{config.FRAME_WIDTH} × {config.FRAME_HEIGHT}",
        },
        "v160_highlights": [
            "Chuẩn hóa mã nhân viên tự động (trim + IN HOA) và chặn tên thiết bị Windows (CON, PRN, COM0–9, LPT0–9).",
            "Kiểm tra nghiêm ngặt dấu phân cách batch '__' và số lượng ảnh mẫu (1–100).",
            "Tự động đóng các phiên quên check-out từ ngày trước khi check-in ngày mới (attendance_db.py).",
            "Kiểm tra tính toàn vẹn vector Qdrant, an toàn hơn khi lỗi ghi một phần và bổ sung luồng xóa nhân viên (--delete).",
            "Bổ sung 3 bộ test mới: test_comprehensive_goal.py, test_registration_audit_fixes.py, test_delete_employee_flow.py.",
            "Cải thiện hiển thị tiếng Việt (core/font_utils.py) và giao diện camera (scripts/test_camera.py).",
        ],
        "models_files": _list_model_files(),
        "core_modules": _list_directory_scripts("core"),
        "scripts": _list_directory_scripts("scripts"),
        "evaluation": _list_directory_scripts("evaluation"),
        "tests": _list_directory_scripts("tests"),
        "readme_preview": readme_text[:15000],
    }


# ---------------------------------------------------------------------------
# Routes — Attendance
# ---------------------------------------------------------------------------

@app.get("/api/attendance")
def get_attendance(
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
):
    s_date = (start_date or "").strip() or None
    e_date = (end_date or "").strip() or None
    q = (search or "").strip() or None

    total = _db.count_records(start_date=s_date, end_date=e_date, search=q)
    total_pages = max(1, math.ceil(total / page_size))
    safe_page = min(page, total_pages)
    offset = (safe_page - 1) * page_size

    records = _db.query_records(
        start_date=s_date,
        end_date=e_date,
        search=q,
        limit=page_size,
        offset=offset,
    )
    stats = _db.get_dashboard_stats(e_date or _today_vn())

    return {
        "records": records,
        "page": safe_page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "stats": stats,
    }


@app.get("/api/attendance/export")
def export_attendance_csv(
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
):
    s_date = (start_date or "").strip() or None
    e_date = (end_date or "").strip() or None
    q = (search or "").strip() or None

    records = _db.query_records(start_date=s_date, end_date=e_date, search=q, limit=None)

    buf = io.StringIO()
    buf.write("\ufeff")  # UTF-8 BOM for Excel Vietnamese compatibility
    fieldnames = [
        "date",
        "employee_id",
        "full_name",
        "check_in_vn",
        "check_out_vn",
        "work_duration",
        "work_seconds",
        "note",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in records:
        writer.writerow({
            "date": r.get("date") or "",
            "employee_id": r.get("employee_id") or "",
            "full_name": r.get("full_name") or "",
            "check_in_vn": r.get("check_in_vn") or "",
            "check_out_vn": r.get("check_out_vn") or "Chưa ra",
            "work_duration": r.get("work_duration") if r.get("check_out_vn") else "",
            "work_seconds": r.get("work_seconds") or 0,
            "note": r.get("note") or "",
        })

    filename = f"attendance_report_{s_date or _today_vn()}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Routes — Employees (Qdrant + v1.6.0 validation/normalization)
# ---------------------------------------------------------------------------

@app.get("/api/employees")
def list_employees():
    ok, data, err = _with_vector_store(
        lambda store: {
            "employees": sorted(
                store.get_all_employees(),
                key=lambda e: str(e.get("employee_id", "")),
            ),
            "vector_count": store.count(),
        }
    )
    if not ok:
        return {"ok": False, "employees": [], "vector_count": 0, "error": err}
    return {"ok": True, **data, "error": None}


@app.post("/api/employees/validate")
def validate_employee(payload: EmployeeValidateRequest):
    raw_id = payload.employee_id or ""
    name = (payload.full_name or "").strip()

    ok, msg = validate_employee_id(raw_id)
    if not ok:
        return {"valid": False, "message": msg}
    ok, msg = validate_full_name(name)
    if not ok:
        return {"valid": False, "message": msg}
    ok, msg = validate_sample_count(payload.samples)
    if not ok:
        return {"valid": False, "message": msg}

    norm_id = normalize_employee_id(raw_id)
    q_ok, exists, q_err = _with_vector_store(lambda s: s.employee_exists(norm_id))
    if q_ok and exists:
        return {
            "valid": False,
            "normalized_id": norm_id,
            "message": f"Mã nhân viên '{norm_id}' đã tồn tại.",
        }
    if not q_ok:
        return {
            "valid": True,
            "normalized_id": norm_id,
            "warning": q_err,
            "message": f"Định dạng hợp lệ (mã chuẩn hóa: {norm_id}; chưa kiểm tra trùng do Qdrant bận).",
        }

    return {
        "valid": True,
        "normalized_id": norm_id,
        "message": f"Thông tin hợp lệ — mã chuẩn hóa: {norm_id}.",
    }


@app.delete("/api/employees/{employee_id}")
def delete_employee(employee_id: str):
    ok_id, err_id = validate_employee_id(employee_id)
    if not ok_id:
        raise HTTPException(status_code=400, detail=err_id)

    norm_id = normalize_employee_id(employee_id)
    ok, deleted, err = _with_vector_store(lambda s: s.delete_employee(norm_id))
    if not ok:
        raise HTTPException(status_code=409, detail=err)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy nhân viên '{norm_id}'.")

    images_removed = _cleanup_employee_images(norm_id)
    return {
        "ok": True,
        "employee_id": norm_id,
        "deleted_vectors": deleted,
        "images_removed": images_removed,
    }


@app.post("/api/actions/register")
def register_employee_camera(payload: EmployeeRegisterRequest):
    raw_id = payload.employee_id or ""
    name = (payload.full_name or "").strip()

    ok, msg = validate_employee_id(raw_id)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    ok, msg = validate_full_name(name)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    ok, msg = validate_sample_count(payload.samples)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)

    norm_id = normalize_employee_id(raw_id)
    q_ok, exists, _ = _with_vector_store(lambda s: s.employee_exists(norm_id))
    if q_ok and exists:
        raise HTTPException(status_code=409, detail=f"Mã nhân viên '{norm_id}' đã tồn tại.")

    args = [
        str(BASE_DIR / "scripts" / "register_employee.py"),
        "--mode", "camera",
        "--id", norm_id,
        "--name", name,
        "--samples", str(payload.samples),
    ]
    return _start_background_script(f"register_{norm_id}", f"Đăng ký {name} ({norm_id})", args)


# ---------------------------------------------------------------------------
# Routes — Launch Camera / Visualize / Dashboard
# ---------------------------------------------------------------------------

@app.post("/api/actions/launch")
def launch_action(payload: LaunchActionRequest):
    action_map = {
        "check_in": (
            "camera_check_in",
            "Camera Check-In",
            [str(BASE_DIR / "scripts" / "test_camera.py"), "--mode", "check_in"],
        ),
        "check_out": (
            "camera_check_out",
            "Camera Check-Out",
            [str(BASE_DIR / "scripts" / "test_camera.py"), "--mode", "check_out"],
        ),
        "camera_auto": (
            "camera_auto",
            "Camera Nhận diện Auto",
            [str(BASE_DIR / "scripts" / "test_camera.py")],
        ),
        "visualize": (
            "visualize",
            "Trực quan hóa Vector 512-D",
            [str(BASE_DIR / "scripts" / "visualize_pipeline.py")],
        ),
        "dashboard": (
            "tk_dashboard",
            "Tkinter Admin Dashboard",
            [str(BASE_DIR / "scripts" / "admin_dashboard.py")],
        ),
    }

    if payload.action not in action_map:
        raise HTTPException(status_code=400, detail=f"Hành động không hợp lệ: {payload.action}")

    task_id, label, args = action_map[payload.action]
    return _start_background_script(task_id, label, args)


@app.get("/api/actions/status")
def get_actions_status():
    return {"processes": _serialize_proc_status()}


@app.post("/api/actions/stop/{task_id}")
def stop_action(task_id: str):
    with _proc_lock:
        info = _running_procs.get(task_id)
        if not info:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
        proc: subprocess.Popen = info["proc"]
        if proc.poll() is None:
            proc.terminate()
            return {"ok": True, "message": f"Đã gửi lệnh dừng tới '{info['label']}'."}
        return {"ok": True, "message": f"Tiến trình '{info['label']}' đã kết thúc trước đó."}


# ---------------------------------------------------------------------------
# Routes — Logs
# ---------------------------------------------------------------------------

@app.get("/api/logs")
def list_logs():
    log_dir = BASE_DIR / "logs"
    if not log_dir.exists():
        return {"files": []}
    files = []
    for p in sorted(log_dir.glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True):
        stat = p.stat()
        files.append({
            "name": p.name,
            "size_kb": round(stat.st_size / 1024, 1),
            "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
        })
    return {"files": files}


@app.get("/api/logs/{filename}")
def read_log(filename: str, lines: int = Query(default=200, ge=10, le=1000)):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")
    log_path = (BASE_DIR / "logs" / filename).resolve()
    log_root = (BASE_DIR / "logs").resolve()
    if log_root not in log_path.parents or not log_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file log.")

    content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    tail = content[-lines:]
    return {
        "name": filename,
        "total_lines": len(content),
        "shown_lines": len(tail),
        "content": "\n".join(tail),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("WEB_PORT", 8000))
    print(f"OLPAI v{APP_VERSION} Web Interface đang chạy tại: http://localhost:{port}")
    uvicorn.run("web_server:app", host="127.0.0.1", port=port, reload=False)
