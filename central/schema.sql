-- Phiên bản 1. Chạy lại nhiều lần vẫn an toàn (IF NOT EXISTS).
CREATE TABLE IF NOT EXISTS server_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    device_id             TEXT PRIMARY KEY,
    name                  TEXT NOT NULL,
    secret_hash           TEXT NOT NULL,
    scopes                TEXT[] NOT NULL,
    is_active             BOOLEAN NOT NULL DEFAULT TRUE,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at          TIMESTAMPTZ,
    acked_cursor          BIGINT NOT NULL DEFAULT 0,
    acked_at              TIMESTAMPTZ,
    clock_offset_seconds  DOUBLE PRECISION,
    pending_attendance    INTEGER NOT NULL DEFAULT 0,
    pending_registrations INTEGER NOT NULL DEFAULT 0,
    app_version           TEXT NOT NULL DEFAULT '',
    last_error            TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS employees (
    employee_uuid UUID PRIMARY KEY,
    employee_id   TEXT NOT NULL,
    full_name     TEXT NOT NULL,
    version       INTEGER NOT NULL DEFAULT 1,
    status        TEXT NOT NULL CHECK (status IN ('ACTIVE', 'DISABLED')),
    generation_id UUID,
    model_version TEXT NOT NULL,
    origin_device TEXT NOT NULL REFERENCES devices(device_id),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    disabled_at   TIMESTAMPTZ
);
-- Mã nhân viên chỉ cần duy nhất trong số người đang hoạt động
CREATE UNIQUE INDEX IF NOT EXISTS uq_employees_active_code ON employees (employee_id) WHERE status = 'ACTIVE';

CREATE TABLE IF NOT EXISTS face_embeddings (
    employee_uuid UUID NOT NULL REFERENCES employees(employee_uuid),
    generation_id UUID NOT NULL,
    sample_index  INTEGER NOT NULL,
    vector        BYTEA NOT NULL,           -- float32 little-endian, đã chuẩn hóa L2
    PRIMARY KEY (employee_uuid, generation_id, sample_index)
);

-- Kết quả của mỗi yêu cầu, để gửi lại không xử lý hai lần
CREATE TABLE IF NOT EXISTS registration_requests (
    request_id    UUID PRIMARY KEY,
    device_id     TEXT NOT NULL REFERENCES devices(device_id),
    operation     TEXT NOT NULL,
    employee_uuid UUID NOT NULL,
    employee_id   TEXT NOT NULL,
    response      JSONB NOT NULL,
    received_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Sự kiện gốc: chỉ thêm, không sửa occurred_at
CREATE TABLE IF NOT EXISTS attendance_events (
    event_id             UUID PRIMARY KEY,
    employee_uuid        UUID NOT NULL REFERENCES employees(employee_uuid),
    device_id            TEXT NOT NULL REFERENCES devices(device_id),
    event_type           TEXT NOT NULL CHECK (event_type IN ('check_in', 'check_out')),
    occurred_at          TIMESTAMPTZ NOT NULL,
    received_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    clock_offset_seconds DOUBLE PRECISION,
    outcome              TEXT NOT NULL DEFAULT 'OK',
    review_reason        TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_employee_time ON attendance_events (employee_uuid, occurred_at);

-- Phiên làm việc: được tính lại từ attendance_events (session_uid = event_id của check-in)
CREATE TABLE IF NOT EXISTS attendance_sessions (
    session_uid   UUID PRIMARY KEY REFERENCES attendance_events(event_id),
    employee_uuid UUID NOT NULL REFERENCES employees(employee_uuid),
    work_date     DATE NOT NULL,
    check_in      TIMESTAMPTZ NOT NULL,
    check_out     TIMESTAMPTZ,
    work_seconds  INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED', 'AUTO_CLOSED', 'DUPLICATE')),
    in_device     TEXT NOT NULL,
    out_device    TEXT
);
CREATE INDEX IF NOT EXISTS ix_sessions_date ON attendance_sessions (work_date, employee_uuid);

-- Mỗi thực thể chỉ giữ số thứ tự thay đổi mới nhất; thiết bị đọc theo seq tăng dần
CREATE SEQUENCE IF NOT EXISTS change_seq;
CREATE TABLE IF NOT EXISTS change_log (
    entity_type TEXT NOT NULL CHECK (entity_type IN ('employee', 'session')),
    entity_id   UUID NOT NULL,
    seq         BIGINT NOT NULL UNIQUE,
    PRIMARY KEY (entity_type, entity_id)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id     BIGSERIAL PRIMARY KEY,
    at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    actor  TEXT NOT NULL,
    action TEXT NOT NULL,
    detail JSONB NOT NULL DEFAULT '{}'
);
