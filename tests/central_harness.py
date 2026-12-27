"""Dựng máy chủ trung tâm thật (uvicorn + PostgreSQL) trên database tạm, dùng cho test và nghiệm thu."""

import socket
import threading
import time
import uuid
from urllib.parse import urlsplit, urlunsplit

import psycopg
import uvicorn

from central.api import create_app
from central.service import CentralService
from central.settings import Settings


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CentralHarness:
    def __init__(self, dsn: str, qdrant_url: str = "memory", **settings):
        self._admin_dsn = dsn
        self.db_name = f"central_test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"CREATE DATABASE {self.db_name}")
        self.dsn = urlunsplit(urlsplit(dsn)._replace(path=f"/{self.db_name}"))
        self.settings = Settings(
            database_url=self.dsn, qdrant_url=qdrant_url, qdrant_collection=self.db_name, **settings
        )
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.service: CentralService = None
        self._server = None
        self._thread = None

    def start(self) -> None:
        self.service = CentralService(self.settings)
        self._server = uvicorn.Server(uvicorn.Config(
            create_app(service=self.service), host="127.0.0.1", port=self.port, log_level="error",
            timeout_graceful_shutdown=2,
        ))
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 30
        while not self._server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                raise RuntimeError("Máy chủ trung tâm không khởi động được.")
            time.sleep(0.05)

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
            self._thread.join(20)
            self._server = None

    def query(self, sql: str, *args):
        with psycopg.connect(self.dsn) as conn:
            return conn.execute(sql, args).fetchall()

    def destroy(self) -> None:
        self.stop()
        if self.settings.qdrant_url != "memory":
            from qdrant_client import QdrantClient

            client = QdrantClient(url=self.settings.qdrant_url)
            client.delete_collection(self.db_name)
            client.close()
        with psycopg.connect(self._admin_dsn, autocommit=True) as conn:
            conn.execute(f"DROP DATABASE IF EXISTS {self.db_name} WITH (FORCE)")
