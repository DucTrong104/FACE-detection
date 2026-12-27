"""
Nghiệm thu đồng bộ nhiều máy (mặc định 10).

Mỗi thiết bị là MỘT TIẾN TRÌNH riêng chạy đúng mã của ứng dụng (SQLite, Qdrant local, luồng đồng bộ nền),
nối tới máy chủ thật qua một cổng mạng riêng có thể ngắt. Khuôn mặt là vector tổng hợp, không cần camera.

    docker compose -f deployment/central/docker-compose.test.yml up -d
    pip install -r requirements-central.txt
    python scripts/acceptance_sync.py
"""

import argparse
import json
import os
import queue
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
for _p in (BASE_DIR, BASE_DIR / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

TZ_VN = timezone(timedelta(hours=7))


def face(seed: int, sample: int = 0) -> np.ndarray:
    base = np.random.default_rng(seed).normal(size=512)
    v = base / np.linalg.norm(base) + 0.01 * np.random.default_rng(1000 * seed + sample).normal(size=512)
    return (v / np.linalg.norm(v)).astype(np.float32)


# ====================================================================== tiến trình thiết bị
def run_agent() -> None:
    """Đọc lệnh JSON từ stdin, trả JSON ra stdout. Đồng bộ chạy nền như trong ứng dụng thật."""
    from unittest.mock import MagicMock, patch

    from loguru import logger

    logger.remove()
    logger.add(Path(os.environ["OLPAI_DATA_DIR"]) / "agent.log", level="DEBUG")

    import core.attendance_db as attendance_db
    from application.workers.sync_worker import create_sync_worker
    from core.pipeline import FaceRecognitionPipeline
    from core.vector_store import VectorStore

    db, vectors = attendance_db.AttendanceDB(), VectorStore()
    vectors.initialize()
    pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
    pipeline._initialized = True
    pipeline.detector, pipeline.recognizer, pipeline.store = MagicMock(), MagicMock(), vectors
    worker = create_sync_worker(db, vectors)
    cycles = {"done": 0}
    run_once = worker.service.run_once

    def counted_run_once():
        result = run_once()
        cycles["done"] += 1
        return result

    worker.service.run_once = counted_run_once
    worker.start()

    def register(employee_id, name, seed):
        ok, msg = pipeline.register_employee(employee_id, name, [], embeddings=[face(seed, i) for i in range(3)])
        worker.notify()
        return {"ok": ok, "message": msg}

    def delete(employee_id):
        worker.request_disable(employee_id)
        pipeline.delete_employee_data(employee_id)

    def recognize(seeds):
        out = []
        for s in seeds:
            best, status = vectors.match_with_status(face(s, 9))
            out.append(best.employee_id if best else status)
        return out

    def attend(seed, mode, at):
        """Nhận diện rồi chấm công, giống luồng kiosk."""
        best, status = vectors.match_with_status(face(seed, 9))
        if best is None:
            return status
        with patch.object(attendance_db, "_now_utc", return_value=datetime.fromisoformat(at)):
            res = db.record(best.employee_id, best.full_name, mode, employee_uuid=best.payload["employee_uuid"])
        worker.notify()
        return res["action"]

    def status():
        st = worker.status
        return {"state": st.state, "message": st.message, "cycles": cycles["done"], "cursor": worker.service.cursor,
                **st.counts}

    def rows():
        from contextlib import closing

        with closing(db._conn()) as conn:
            return [list(r) for r in conn.execute(
                "SELECT session_uid, employee_id, date, check_in, check_out, work_seconds, note FROM attendance "
                "WHERE sync_status='synced' ORDER BY session_uid"
            )]

    commands = {
        "register": register, "delete": delete, "recognize": recognize, "attend": attend,
        "status": status, "rows": rows, "sync_now": lambda: worker.sync_now(),
    }
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req["cmd"] == "exit":
            break
        try:
            reply = {"result": commands[req["cmd"]](**req["args"])}
        except Exception as exc:
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(reply), flush=True)
    worker.stop()
    vectors.close()


# ====================================================================== mạng có thể ngắt
class Link:
    """Cổng chuyển tiếp TCP giữa một thiết bị và máy chủ; `up=False` tương đương rút dây mạng."""

    def __init__(self, target_port: int):
        self._target = ("127.0.0.1", target_port)
        self.up = True
        self._open = set()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def cut(self) -> None:
        self.up = False
        for s in list(self._open):
            self._shut(s)

    def restore(self) -> None:
        self.up = True

    def close(self) -> None:
        self.cut()
        self._listener.close()

    @staticmethod
    def _shut(sock) -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            if not self.up:
                client.close()
                continue
            try:
                server = socket.create_connection(self._target, timeout=5)
                server.settimeout(None)
            except OSError:
                client.close()
                continue
            self._open |= {client, server}
            for a, b in ((client, server), (server, client)):
                threading.Thread(target=self._pump, args=(a, b), daemon=True).start()

    def _pump(self, src, dst) -> None:
        try:
            while data := src.recv(65536):
                dst.sendall(data)
        except OSError:
            pass
        finally:
            self._shut(src)
            self._shut(dst)
            self._open.discard(src)
            src.close()


# ====================================================================== điều khiển
class Device:
    def __init__(self, name: str, token: str, server_port: int, root: Path):
        self.name, self._token, self._dir = name, token, root / name
        self._dir.mkdir(parents=True)
        self.link = Link(server_port)
        self._proc = None
        self.start()

    def start(self) -> None:
        env = {
            **os.environ,
            "OLPAI_DATA_DIR": str(self._dir), "QDRANT_MODE": "local",
            "QDRANT_LOCAL_PATH": str(self._dir / "qdrant"), "SQLITE_DB_PATH": str(self._dir / "attendance.db"),
            "SYNC_ENABLED": "true", "SYNC_SERVER_URL": f"http://127.0.0.1:{self.link.port}",
            "SYNC_DEVICE_TOKEN": self._token, "SYNC_CA_FILE": "", "SYNC_INTERVAL_SEC": "1",
            "MAX_SHIFT_HOURS": "12", "SIMILARITY_THRESHOLD": "0.5", "INSIGHTFACE_MODEL": "buffalo_l",
            "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        }
        self._replies: queue.Queue = queue.Queue()
        self._err = open(self._dir / "stderr.log", "ab")
        self._proc = subprocess.Popen(
            [sys.executable, "-W", "ignore", str(Path(__file__).resolve()), "--agent"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err, env=env, text=True, encoding="utf-8",
        )
        threading.Thread(target=self._read, args=(self._proc.stdout, self._replies), daemon=True).start()

    @staticmethod
    def _read(stream, replies) -> None:
        for line in stream:
            replies.put(line)
        replies.put(None)

    def _reply(self, timeout: float = 90):
        try:
            line = self._replies.get(timeout=timeout)
        except queue.Empty:
            line = None
        if line is None:
            tail = (self._dir / "stderr.log").read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"{self.name} không trả lời.\n{tail}")
        return json.loads(line)

    def wait_ready(self) -> None:
        self._reply()

    def __getattr__(self, cmd: str):
        def _call(*args, **kwargs):
            names = {"register": ["employee_id", "name", "seed"], "delete": ["employee_id"], "recognize": ["seeds"],
                     "attend": ["seed", "mode", "at"]}.get(cmd, [])
            self._proc.stdin.write(json.dumps({"cmd": cmd, "args": {**dict(zip(names, args)), **kwargs}}) + "\n")
            self._proc.stdin.flush()
            reply = self._reply()
            if "error" in reply:
                raise RuntimeError(f"{self.name}.{cmd}: {reply['error']}")
            return reply["result"]

        if cmd.startswith("_"):
            raise AttributeError(cmd)
        return _call

    def kill(self) -> None:
        """Tắt nóng, không cho dọn dẹp (như mất điện)."""
        self._proc.kill()
        self._proc.wait()
        self._err.close()

    def shutdown(self) -> None:
        try:
            self._proc.stdin.write('{"cmd": "exit"}\n')
            self._proc.stdin.flush()
            self._proc.wait(20)
        except (OSError, subprocess.TimeoutExpired):
            self._proc.kill()
            self._proc.wait()
        self._err.close()
        self.link.close()


class Acceptance:
    def __init__(self, central, count: int, root: Path, seed: int):
        from central.service import KIOSK_SCOPES, SCOPES

        self.central, self.rng = central, random.Random(seed)
        self.accepted = 0   # số lượt chấm công các máy đã chấp nhận
        self.people = {}    # seed khuôn mặt → mã nhân viên mong đợi
        print(f"Khởi động {count} thiết bị...")
        self.devices = [
            Device(f"KIOSK-{i:02d}", central.service.create_device(
                f"KIOSK-{i:02d}", scopes=SCOPES if i == 1 else KIOSK_SCOPES), central.port, root)
            for i in range(1, count + 1)
        ]
        for d in self.devices:
            d.wait_ready()

    # -------------------------------------------------------------- tiện ích
    def attend(self, device: Device, seed: int, mode: str, when: datetime) -> str:
        action = device.attend(seed, mode, when.isoformat())
        self.accepted += action in ("check_in", "check_out")
        return action

    def converge(self, devices=None, timeout: float = 90) -> float:
        """Đợi các máy gửi hết và nhận hết. Trả về số giây đã đợi."""
        devices = devices or self.devices
        start = time.monotonic()
        # Mỗi máy phải xong 2 vòng kể từ bây giờ: vòng đầu có thể đã bắt đầu trước dữ liệu mới nhất
        target = {d.name: d.status()["cycles"] + 2 for d in devices}
        while True:
            for d in devices:
                d.sync_now()
            # Hỏi thiết bị TRƯỚC, máy chủ SAU. Ngược lại thì một máy vừa gửi xong nhưng chưa nhận kết quả
            # về sẽ bị coi nhầm là đã đồng bộ (dễ gặp trên máy chậm).
            states = [(d.name, d.status()) for d in devices]
            latest = self.central.query("SELECT COALESCE(MAX(seq), 0) FROM change_log")[0][0]
            lag = [
                (name, s) for name, s in states
                if s["cycles"] < target[name] or s["cursor"] != latest or s["pending_attendance"] or s["pending_registrations"]
            ]
            if not lag:
                return time.monotonic() - start
            if time.monotonic() - start > timeout:
                raise AssertionError(f"Quá {timeout:.0f}s vẫn chưa đồng bộ xong (máy chủ ở {latest}): {lag[:3]}")
            time.sleep(0.2)

    def check_everyone_recognized(self, devices=None) -> None:
        seeds = list(self.people)
        expected = [self.people[s] for s in seeds]
        for d in devices or self.devices:
            got = d.recognize(seeds)
            assert got == expected, f"{d.name} nhận diện sai: {dict(zip(expected, got))}"

    def check_same_attendance(self) -> int:
        reference = self.devices[0].rows()
        for d in self.devices[1:]:
            rows = d.rows()
            diff = [r for r in rows if r not in reference] + [r for r in reference if r not in rows]
            assert rows == reference, f"{d.name} lệch chấm công: {diff[:3]}"
        return len(reference)

    # -------------------------------------------------------------- kịch bản
    def s01_enroll_everywhere(self) -> str:
        """Mỗi máy đăng ký một người, mọi máy nhận ra tất cả"""
        for i, d in enumerate(self.devices, 1):
            assert d.register(f"EMP{i:03d}", f"Nhân Viên {i}", i)["ok"]
            self.people[i] = f"EMP{i:03d}"
        waited = self.converge()
        self.check_everyone_recognized()
        return f"{len(self.devices) * len(self.people)} lượt nhận diện đúng, đồng bộ trong {waited:.1f}s"

    def s02_in_here_out_there(self) -> str:
        """Check-in ở một máy, check-out ở máy khác"""
        a, b = self.devices[0], self.devices[-1]
        day = datetime(2026, 12, 1, 8, 0, tzinfo=TZ_VN)
        assert self.attend(a, 1, "check_in", day) == "check_in"
        self.converge()
        assert self.attend(b, 1, "check_in", day + timedelta(hours=1)) == "rejected", "máy B phải biết phiên đang mở"
        assert self.attend(b, 1, "check_out", day + timedelta(hours=9)) == "check_out"
        self.converge()
        self.check_same_attendance()
        row = [r for r in a.rows() if r[1] == "EMP001"][0]
        assert row[5] == 9 * 3600 and b.name in row[6], row
        return f"9 giờ công, ghi chú: {row[6]}"

    def s03_offline_enroll_and_attend(self) -> str:
        """Máy mất mạng vẫn đăng ký và chấm công, có mạng lại thì tự gửi"""
        d = self.devices[1]
        d.link.cut()
        assert d.register("OFF001", "Người Mới", 101)["ok"]
        day = datetime(2026, 12, 2, 8, 0, tzinfo=TZ_VN)
        assert self.attend(d, 101, "check_in", day) == "check_in"
        assert self.attend(d, 101, "check_out", day + timedelta(hours=8)) == "check_out"
        time.sleep(3)
        s = d.status()
        assert (s["state"], s["pending_attendance"], s["pending_registrations"]) == ("offline", 2, 1), s
        assert self.devices[2].recognize([101]) == ["unknown"]
        d.link.restore()
        waited = self.converge()
        self.people[101] = "OFF001"
        self.check_everyone_recognized()
        self.check_same_attendance()
        return f"gửi xong sau {waited:.1f}s kể từ khi có mạng"

    def s04_two_offline_devices_conflict(self) -> str:
        """Hai máy cùng mất mạng, một người chấm ở cả hai"""
        a, b = self.devices[2], self.devices[3]
        a.link.cut()
        b.link.cut()
        day = datetime(2026, 12, 3, 8, 0, tzinfo=TZ_VN)
        for d, late in ((a, 3), (b, 0)):
            assert self.attend(d, 2, "check_in", day + timedelta(minutes=late)) == "check_in"
            assert self.attend(d, 2, "check_out", day + timedelta(hours=9, minutes=late)) == "check_out"
        a.link.restore()
        b.link.restore()
        self.converge()
        self.check_same_attendance()
        rows = [r for r in a.rows() if r[1] == "EMP002" and r[2] == "2026-12-03"]
        worked = sum(r[5] for r in rows)
        assert len(rows) == 2 and worked == 9 * 3600, rows
        return "giữ lượt sớm nhất, tính đúng 9 giờ, lượt trùng vẫn được lưu để đối chiếu"

    def s05_same_face_two_codes(self) -> str:
        """Hai máy offline đăng ký cùng một khuôn mặt với hai mã"""
        a, b = self.devices[4], self.devices[5]
        a.link.cut()
        b.link.cut()
        assert a.register("DUPA", "Người Trùng", 201)["ok"] and b.register("DUPB", "Người Trùng", 201)["ok"]
        a.link.restore()
        b.link.restore()
        self.converge()
        winners = {tuple(d.recognize([201])) for d in self.devices}
        assert len(winners) == 1 and winners <= {("DUPA",), ("DUPB",)}, winners
        self.people[201] = winners.pop()[0]
        rejected = a.status()["rejected_registrations"] + b.status()["rejected_registrations"]
        assert rejected == 1, rejected
        return f"máy chủ chỉ duyệt {self.people[201]}, mã kia bị khóa tại máy đăng ký"

    def s06_power_loss(self) -> str:
        """Tắt nóng thiết bị khi còn dữ liệu chưa gửi"""
        d = self.devices[6]
        d.link.cut()
        day = datetime(2026, 12, 4, 8, 0, tzinfo=TZ_VN)
        for n in range(3, 9):
            assert self.attend(d, n, "check_in", day + timedelta(minutes=n)) == "check_in"
        d.kill()
        d.link.restore()
        d.start()
        d.wait_ready()
        self.converge()
        self.check_same_attendance()
        self.check_everyone_recognized([d])
        return "6 lượt chấm công không mất lượt nào"

    def s07_server_restart(self) -> str:
        """Máy chủ tắt giữa giờ làm rồi bật lại"""
        self.central.stop()
        day = datetime(2026, 12, 4, 17, 0, tzinfo=TZ_VN)
        for n, d in zip(range(3, 9), self.devices[1:7]):
            assert self.attend(d, n, "check_out", day) == "check_out", f"{d.name} phải chấm công được khi máy chủ tắt"
        self.central.start()
        waited = self.converge()
        self.check_same_attendance()
        return f"6 máy vẫn check-out được, đồng bộ xong sau {waited:.1f}s"

    def s08_disable_with_one_device_offline(self) -> str:
        """Vô hiệu hóa nhân viên khi có máy đang mất mạng"""
        admin, away = self.devices[0], self.devices[-2]
        away.link.cut()
        admin.delete("OFF001")
        self.converge([d for d in self.devices if d is not away])
        assert admin.recognize([101]) == ["unknown"] and self.devices[4].recognize([101]) == ["unknown"]
        away.link.restore()
        self.converge()
        assert away.recognize([101]) == ["unknown"]
        del self.people[101]
        self.check_same_attendance()
        return "khuôn mặt bị gỡ khỏi mọi máy, lịch sử chấm công vẫn còn"

    def s09_random_soak(self) -> str:
        """Chạy ngẫu nhiên: chấm công dồn dập, mạng chập chờn, tắt nóng"""
        clock = datetime(2026, 12, 10, 7, 0, tzinfo=TZ_VN)
        cuts = kills = 0
        for _ in range(400):
            clock += timedelta(minutes=self.rng.randint(1, 40))
            d = self.rng.choice(self.devices)
            roll = self.rng.random()
            if roll < 0.06:
                d.link.cut()
                cuts += 1
            elif roll < 0.14:
                d.link.restore()
            elif roll < 0.15:
                d.kill()
                d.start()
                d.wait_ready()
                kills += 1
            else:
                self.attend(d, self.rng.choice(list(self.people)), self.rng.choice(["check_in", "check_out"]), clock)
        for d in self.devices:
            d.link.restore()
        waited = self.converge(timeout=180)
        sessions = self.check_same_attendance()
        self.check_everyone_recognized()
        return f"{cuts} lần rớt mạng, {kills} lần tắt nóng, {sessions} phiên giống nhau trên mọi máy ({waited:.1f}s)"

    def s10_nothing_lost_or_duplicated(self) -> str:
        """Đối soát cuối: không mất, không ghi trùng"""
        from central.sessions import Event, build_sessions

        stored = self.central.query(
            "SELECT event_id, event_type, occurred_at, device_id, employee_uuid FROM attendance_events")
        assert len(stored) == self.accepted, f"thiết bị ghi {self.accepted}, máy chủ có {len(stored)}"
        assert all(d.status()["rejected_attendance"] == 0 for d in self.devices)
        by_employee = {}
        for eid, kind, at, dev, emp in stored:
            by_employee.setdefault(emp, []).append(Event(str(eid), kind, at, dev))
        expected = sorted(
            (s.session_uid, s.status, s.work_seconds)
            for evs in by_employee.values() for s in build_sessions(evs, timedelta(hours=12))[0]
        )
        actual = sorted((str(a), b, c) for a, b, c in self.central.query(
            "SELECT session_uid, status, work_seconds FROM attendance_sessions"))
        assert actual == expected, "phiên trên máy chủ khác kết quả tính lại từ sự kiện gốc"
        assert len(self.devices[0].rows()) == len(actual)
        return f"{len(stored)}/{self.accepted} sự kiện, {len(actual)} phiên khớp hoàn toàn"

    def run(self) -> bool:
        ok = True
        names = sorted(n for n in dir(type(self)) if n[0] == "s" and n[1:3].isdigit())
        for name in names:
            fn = getattr(self, name)
            start = time.monotonic()
            try:
                detail, mark = fn(), "ĐẠT "
            except (AssertionError, RuntimeError) as exc:
                detail, mark, ok = str(exc), "LỖI ", False
            print(f"[{mark}] {fn.__doc__.strip()}\n        {detail}  ({time.monotonic() - start:.1f}s)", flush=True)
            if mark == "LỖI ":
                break  # các kịch bản nối tiếp nhau, chạy tiếp sẽ báo lỗi dây chuyền
        return ok

    def close(self) -> None:
        for d in self.devices:
            d.shutdown()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Nghiệm thu đồng bộ nhiều máy")
    parser.add_argument("--devices", type=int, default=10, help="Số thiết bị (tối thiểu 9)")
    parser.add_argument("--dsn", default=os.getenv("CENTRAL_TEST_DSN", "postgresql://central:central@127.0.0.1:5433/central"))
    parser.add_argument("--qdrant", default=os.getenv("CENTRAL_TEST_QDRANT", "http://127.0.0.1:6335"))
    parser.add_argument("--seed", type=int, default=2026, help="Hạt giống cho kịch bản ngẫu nhiên")
    parser.add_argument("--keep", action="store_true", help="Giữ lại dữ liệu và log của các thiết bị")
    args = parser.parse_args()
    if args.devices < 9:
        parser.error("cần ít nhất 9 thiết bị")

    from central_harness import CentralHarness

    root = Path(tempfile.mkdtemp(prefix="nghiem_thu_"))
    central = CentralHarness(args.dsn, qdrant_url=args.qdrant)
    run = None
    try:
        central.start()
        run = Acceptance(central, args.devices, root, args.seed)
        ok = run.run()
        print("\nKẾT QUẢ: " + ("ĐẠT TOÀN BỘ" if ok else "CÓ LỖI") + f" với {args.devices} thiết bị, seed {args.seed}")
        if not ok or args.keep:
            args.keep = True
            print(f"Log từng thiết bị: {root}")
        return 0 if ok else 1
    finally:
        if run is not None:
            run.close()
        central.destroy()
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    if "--agent" in sys.argv:
        run_agent()
    else:
        sys.exit(main())
