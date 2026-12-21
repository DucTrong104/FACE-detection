const state = {
  activeTab: "overview",
  attPage: 1,
  attPageSize: 50,
  today: "",
  systemLoaded: false,
  logsLoaded: false,
};

const TAB_TITLES = {
  overview: [
    "Tổng quan hệ thống (v1.6.0)",
    "Theo dõi chấm công thời gian thực (GMT+7) và điều khiển nhận diện",
  ],
  attendance: [
    "Bảng chấm công",
    "Tìm kiếm, lọc theo khoảng ngày, phân trang và xuất báo cáo CSV",
  ],
  employees: [
    "Quản lý nhân viên",
    "Chuẩn hóa mã ID, kiểm tra hợp lệ v1.6.0, xóa đồng bộ & mở camera đăng ký",
  ],
  system: [
    "Hệ thống & Điểm mới v1.6.0",
    "Tổng hợp thay đổi PR #8, kiến trúc pipeline và cấu hình model ONNX",
  ],
  logs: [
    "Nhật ký & Tài liệu",
    "Theo dõi file logs/ của hệ thống và xem nhanh README.md",
  ],
};

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showToast(message, type = "ok") {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.className = `toast ${type}`;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    el.classList.add("hidden");
  }, 3800);
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.message || `HTTP ${res.status}`);
  }
  return data;
}

function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tab);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tab}`);
  });
  const [title, sub] = TAB_TITLES[tab] || ["OLPAI", ""];
  document.getElementById("pageTitle").textContent = title;
  document.getElementById("pageSubtitle").textContent = sub;

  if (tab === "overview") loadOverview();
  if (tab === "attendance") loadAttendance();
  if (tab === "employees") loadEmployees();
  if (tab === "system" && !state.systemLoaded) loadSystemInfo();
  if (tab === "logs" && !state.logsLoaded) loadLogsAndDocs();
}

// ---------------------------------------------------------------------------
// Overview
// ---------------------------------------------------------------------------

async function loadOverview() {
  try {
    const data = await apiJson("/api/overview");
    state.today = data.today;
    document.getElementById("todayBadge").textContent = `GMT+7: ${data.today}`;
    document.getElementById("kpiDateLabel").textContent = `Ngày ${data.stats.date}`;
    document.getElementById("kpiCheckedIn").textContent = data.stats.checked_in;
    document.getElementById("kpiNotOut").textContent = data.stats.not_checked_out;
    document.getElementById("kpiCheckedOut").textContent = data.stats.checked_out;
    document.getElementById("kpiTotalRecords").textContent =
      `Tổng lịch sử: ${data.total_all_records}`;

    const q = data.qdrant || {};
    const banner = document.getElementById("qdrantBanner");
    const statusPill = document.getElementById("sidebarStatus");
    const statusText = document.getElementById("sidebarStatusText");

    if (q.employee_count !== null && q.employee_count !== undefined) {
      document.getElementById("kpiTotalEmp").textContent = q.employee_count;
      document.getElementById("kpiVectors").textContent =
        `Qdrant: ${q.vector_count} vector`;
      banner.classList.add("hidden");
      statusPill.classList.remove("warn");
      statusText.textContent = "Hệ thống sẵn sàng";
    } else {
      document.getElementById("kpiTotalEmp").textContent = "—";
      document.getElementById("kpiVectors").textContent = "Qdrant đang bận/khóa";
      banner.textContent = q.error || "Không thể đọc Qdrant lúc này.";
      banner.classList.remove("hidden");
      statusPill.classList.add("warn");
      statusText.textContent = "Qdrant đang bận";
    }

    const tbody = document.getElementById("recentAttendanceBody");
    if (!data.recent_records.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">Chưa có bản ghi chấm công nào.</td></tr>`;
    } else {
      tbody.innerHTML = data.recent_records
        .map((r) => {
          const outCell = r.check_out_vn
            ? `<span class="badge badge-green">${esc(r.check_out_vn)}</span>`
            : `<span class="badge badge-amber">Chưa ra</span>`;
          const dur = r.check_out_vn ? esc(r.work_duration) : "--";
          return `
            <tr>
              <td>${esc(r.date)}</td>
              <td><strong>${esc(r.employee_id)}</strong></td>
              <td>${esc(r.full_name)}</td>
              <td>${esc(r.check_in_vn || "--")}</td>
              <td>${outCell}</td>
              <td>${dur}</td>
            </tr>
          `;
        })
        .join("");
    }

    const cfg = data.config;
    document.getElementById("overviewConfigList").innerHTML = [
      ["Phiên bản", `v${data.version || "1.6.0"}`],
      ["Model nhận diện", `${cfg.model} (${cfg.embedding_dim}-D)`],
      ["Runtime Provider", cfg.active_provider],
      ["Ngưỡng Similarity", cfg.similarity_threshold],
      ["Ambiguity Gap", cfg.ambiguity_gap],
      ["Qdrant Mode", `${cfg.qdrant_mode} / ${cfg.qdrant_collection}`],
      ["Số file ONNX cục bộ", `${data.models_files.length} files`],
    ]
      .map(
        ([k, v]) =>
          `<div class="info-row"><span>${esc(k)}</span><span>${esc(v)}</span></div>`
      )
      .join("");

    renderProcesses(data.processes || []);
  } catch (err) {
    showToast(`Lỗi tải tổng quan: ${err.message}`, "err");
  }
}

function renderProcesses(procs) {
  const box = document.getElementById("processList");
  if (!procs.length) {
    box.innerHTML = `<div class="muted">Chưa có tiến trình nào được khởi chạy từ web.</div>`;
    return;
  }
  box.innerHTML = procs
    .map((p) => {
      const badge =
        p.status === "running"
          ? `<span class="badge badge-green">Đang chạy (PID ${p.pid})</span>`
          : `<span class="badge badge-gray">Đã thoát (${p.exit_code})</span>`;
      const stopBtn =
        p.status === "running"
          ? `<button class="btn btn-danger" onclick="stopProcess('${esc(p.id)}')">Dừng</button>`
          : "";
      return `
        <div class="proc-item">
          <div>
            <strong>${esc(p.label)}</strong><br/>
            <span class="muted">${esc(p.started_at)}</span>
          </div>
          <div style="display:flex;align-items:center;gap:6px;">
            ${badge}
            ${stopBtn}
          </div>
        </div>
      `;
    })
    .join("");
}

async function refreshProcesses() {
  try {
    const data = await apiJson("/api/actions/status");
    renderProcesses(data.processes || []);
  } catch (err) {
    showToast(err.message, "err");
  }
}

async function launchAction(action) {
  try {
    const res = await apiJson("/api/actions/launch", {
      method: "POST",
      body: JSON.stringify({ action }),
    });
    showToast(res.message, res.ok ? "ok" : "err");
    refreshProcesses();
  } catch (err) {
    showToast(`Lỗi khởi chạy: ${err.message}`, "err");
  }
}

async function stopProcess(taskId) {
  try {
    const res = await apiJson(`/api/actions/stop/${encodeURIComponent(taskId)}`, {
      method: "POST",
    });
    showToast(res.message, "ok");
    setTimeout(refreshProcesses, 500);
  } catch (err) {
    showToast(err.message, "err");
  }
}

// ---------------------------------------------------------------------------
// Attendance
// ---------------------------------------------------------------------------

function getAttendanceParams() {
  const params = new URLSearchParams();
  const s = document.getElementById("filterSearch").value.trim();
  const start = document.getElementById("filterStart").value.trim();
  const end = document.getElementById("filterEnd").value.trim();
  if (s) params.set("search", s);
  if (start) params.set("start_date", start);
  if (end) params.set("end_date", end);
  return params;
}

async function loadAttendance() {
  try {
    const params = getAttendanceParams();
    params.set("page", String(state.attPage));
    params.set("page_size", String(state.attPageSize));

    const data = await apiJson(`/api/attendance?${params.toString()}`);
    state.attPage = data.page;

    document.getElementById("attTableSummary").textContent =
      `Bản ghi chấm công (${data.total})`;
    document.getElementById("attStatsInline").textContent =
      `Ngày ${data.stats.date}: ${data.stats.checked_in} check-in · ${data.stats.not_checked_out} chưa ra · ${data.stats.checked_out} đã ra`;
    document.getElementById("pageInfo").textContent =
      `Trang ${data.page} / ${data.total_pages} (Tổng: ${data.total})`;
    document.getElementById("btnPrevPage").disabled = data.page <= 1;
    document.getElementById("btnNextPage").disabled = data.page >= data.total_pages;

    const tbody = document.getElementById("attendanceBody");
    if (!data.records.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">Không có dữ liệu phù hợp bộ lọc.</td></tr>`;
      return;
    }

    tbody.innerHTML = data.records
      .map((r) => {
        const out = r.check_out_vn
          ? `<span class="badge badge-green">${esc(r.check_out_vn)}</span>`
          : `<span class="badge badge-amber">Chưa ra</span>`;
        const dur = r.check_out_vn ? esc(r.work_duration) : "--";
        return `
          <tr>
            <td>${esc(r.date)}</td>
            <td><strong>${esc(r.employee_id)}</strong></td>
            <td>${esc(r.full_name)}</td>
            <td>${esc(r.check_in_vn || "--")}</td>
            <td>${out}</td>
            <td>${dur}</td>
            <td>${esc(r.note || "")}</td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    showToast(`Lỗi tải chấm công: ${err.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Employees
// ---------------------------------------------------------------------------

async function loadEmployees() {
  const tbody = document.getElementById("employeesBody");
  const banner = document.getElementById("empErrorBanner");
  try {
    const data = await apiJson("/api/employees");
    if (!data.ok) {
      banner.textContent = data.error || "Không thể truy cập Qdrant.";
      banner.classList.remove("hidden");
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">Không có dữ liệu.</td></tr>`;
      return;
    }
    banner.classList.add("hidden");
    if (!data.employees.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">Chưa có nhân viên nào được đăng ký.</td></tr>`;
      return;
    }
    tbody.innerHTML = data.employees
      .map(
        (e) => `
          <tr>
            <td><strong>${esc(e.employee_id)}</strong></td>
            <td>${esc(e.full_name)}</td>
            <td><span class="badge badge-info">${esc(e.sample_count)} mẫu</span></td>
            <td>${esc(e.model_version || "buffalo_l")}</td>
            <td>
              <button class="btn btn-danger" onclick="deleteEmployee('${esc(e.employee_id)}')">Xóa</button>
            </td>
          </tr>
        `
      )
      .join("");
  } catch (err) {
    showToast(`Lỗi tải nhân viên: ${err.message}`, "err");
  }
}

async function deleteEmployee(empId) {
  if (!confirm(`Xóa toàn bộ vector và thư mục ảnh đăng ký của nhân viên '${empId}'?`)) return;
  try {
    const res = await apiJson(`/api/employees/${encodeURIComponent(empId)}`, {
      method: "DELETE",
    });
    const extra = res.images_removed ? " và đã dọn thư mục ảnh" : "";
    showToast(`Đã xóa ${res.deleted_vectors} vector của ${res.employee_id}${extra}.`, "ok");
    loadEmployees();
  } catch (err) {
    showToast(`Lỗi xóa: ${err.message}`, "err");
  }
}

function setRegFeedback(message, isOk) {
  const el = document.getElementById("regFeedback");
  el.textContent = message;
  el.className = `form-feedback ${isOk ? "ok" : "err"}`;
}

// ---------------------------------------------------------------------------
// System & Architecture
// ---------------------------------------------------------------------------

async function loadSystemInfo() {
  try {
    const data = await apiJson("/api/system/info");
    state.systemLoaded = true;

    const highlights = data.v160_highlights || [];
    document.getElementById("v160Highlights").innerHTML = highlights
      .map((h) => `<li>${esc(h)}</li>`)
      .join("");

    document.getElementById("systemConfigBody").innerHTML = Object.entries(
      data.config
    )
      .map(
        ([k, v]) => `
          <tr>
            <td><code>${esc(k)}</code></td>
            <td>${esc(Array.isArray(v) ? v.join(", ") : v)}</td>
          </tr>
        `
      )
      .join("");

    document.getElementById("modelsBody").innerHTML = data.models_files.length
      ? data.models_files
          .map(
            (m) => `<tr><td><code>${esc(m.name)}</code></td><td>${m.size_mb} MB</td></tr>`
          )
          .join("")
      : `<tr><td colspan="2" class="empty-cell">Chưa tải model ONNX cục bộ (tự tải khi chạy camera lần đầu).</td></tr>`;

    const groups = [
      ["core/", data.core_modules],
      ["scripts/", data.scripts],
      ["evaluation/", data.evaluation],
      ["tests/", data.tests],
    ];

    document.getElementById("modulesGrid").innerHTML = groups
      .map(
        ([title, items]) => `
          <div class="module-box">
            <h3>${esc(title)} (${items.length})</h3>
            <ul>
              ${items.map((i) => `<li>${esc(i.name)}</li>`).join("")}
            </ul>
          </div>
        `
      )
      .join("");

    document.getElementById("readmeContent").textContent =
      data.readme_preview || "(Không có nội dung README.md)";
  } catch (err) {
    showToast(`Lỗi tải thông tin hệ thống: ${err.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Logs
// ---------------------------------------------------------------------------

async function loadLogsAndDocs() {
  try {
    const [logsRes, sysRes] = await Promise.all([
      apiJson("/api/logs"),
      state.systemLoaded ? Promise.resolve(null) : apiJson("/api/system/info"),
    ]);
    state.logsLoaded = true;

    if (sysRes) {
      document.getElementById("readmeContent").textContent =
        sysRes.readme_preview || "(Không có nội dung README.md)";
    }

    const sel = document.getElementById("logFileSelect");
    if (!logsRes.files.length) {
      sel.innerHTML = `<option value="">(Không có file log)</option>`;
      document.getElementById("logContent").textContent =
        "Chưa có file log nào trong thư mục logs/.";
      return;
    }

    sel.innerHTML = logsRes.files
      .map(
        (f) =>
          `<option value="${esc(f.name)}">${esc(f.name)} (${f.size_kb} KB)</option>`
      )
      .join("");
    await readSelectedLog();
  } catch (err) {
    showToast(`Lỗi tải nhật ký: ${err.message}`, "err");
  }
}

async function readSelectedLog() {
  const filename = document.getElementById("logFileSelect").value;
  const lines = document.getElementById("logLinesSelect").value;
  if (!filename) return;
  try {
    const data = await apiJson(
      `/api/logs/${encodeURIComponent(filename)}?lines=${lines}`
    );
    document.getElementById("logMeta").textContent =
      `File: logs/${data.name} — Hiển thị ${data.shown_lines} / ${data.total_lines} dòng`;
    const viewer = document.getElementById("logContent");
    viewer.textContent = data.content || "(File log trống)";
    viewer.scrollTop = viewer.scrollHeight;
  } catch (err) {
    showToast(`Không đọc được log: ${err.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Init events
// ---------------------------------------------------------------------------

document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

document.getElementById("btnRefreshAll").addEventListener("click", () => {
  if (state.activeTab === "overview") loadOverview();
  if (state.activeTab === "attendance") loadAttendance();
  if (state.activeTab === "employees") loadEmployees();
  if (state.activeTab === "system") loadSystemInfo();
  if (state.activeTab === "logs") readSelectedLog();
  showToast("Đã làm mới dữ liệu.", "ok");
});

document.getElementById("attendanceFilterForm").addEventListener("submit", (e) => {
  e.preventDefault();
  state.attPage = 1;
  loadAttendance();
});

document.getElementById("btnFilterToday").addEventListener("click", () => {
  document.getElementById("filterSearch").value = "";
  document.getElementById("filterStart").value = state.today || "";
  document.getElementById("filterEnd").value = state.today || "";
  state.attPage = 1;
  loadAttendance();
});

document.getElementById("btnFilterAll").addEventListener("click", () => {
  document.getElementById("filterSearch").value = "";
  document.getElementById("filterStart").value = "";
  document.getElementById("filterEnd").value = "";
  state.attPage = 1;
  loadAttendance();
});

document.getElementById("btnPrevPage").addEventListener("click", () => {
  if (state.attPage > 1) {
    state.attPage -= 1;
    loadAttendance();
  }
});

document.getElementById("btnNextPage").addEventListener("click", () => {
  state.attPage += 1;
  loadAttendance();
});

document.getElementById("btnExportCsv").addEventListener("click", () => {
  const params = getAttendanceParams();
  window.location.href = `/api/attendance/export?${params.toString()}`;
  showToast("Đang tải file CSV...", "ok");
});

document.getElementById("btnReloadEmployees").addEventListener("click", loadEmployees);

// Live normalized ID preview (v1.6.0)
document.getElementById("regId").addEventListener("input", (e) => {
  const raw = e.target.value;
  const norm = raw.trim().toUpperCase();
  const preview = document.getElementById("normIdPreview");
  preview.textContent = norm ? `Mã chuẩn hóa: ${norm}` : "";
});

document.getElementById("btnValidateEmp").addEventListener("click", async () => {
  const employee_id = document.getElementById("regId").value;
  const full_name = document.getElementById("regName").value.trim();
  const samples = parseInt(document.getElementById("regSamples").value || "5", 10);
  try {
    const res = await apiJson("/api/employees/validate", {
      method: "POST",
      body: JSON.stringify({ employee_id, full_name, samples }),
    });
    setRegFeedback(res.message, !!res.valid);
  } catch (err) {
    setRegFeedback(err.message, false);
  }
});

document.getElementById("registerForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const employee_id = document.getElementById("regId").value;
  const full_name = document.getElementById("regName").value.trim();
  const samples = parseInt(document.getElementById("regSamples").value || "5", 10);
  try {
    const res = await apiJson("/api/actions/register", {
      method: "POST",
      body: JSON.stringify({ employee_id, full_name, samples }),
    });
    setRegFeedback(res.message, !!res.ok);
    showToast(res.message, res.ok ? "ok" : "err");
  } catch (err) {
    setRegFeedback(err.message, false);
    showToast(err.message, "err");
  }
});

document.getElementById("logFileSelect").addEventListener("change", readSelectedLog);
document.getElementById("logLinesSelect").addEventListener("change", readSelectedLog);
document.getElementById("btnReloadLog").addEventListener("click", readSelectedLog);

// Initial load
loadOverview();
