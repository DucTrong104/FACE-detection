# Đồng bộ nhiều máy chấm công

Một máy chủ trung tâm giữ hồ sơ nhân viên và chấm công chung. Mỗi máy chấm công vẫn có đủ dữ liệu của riêng mình, nên **mất mạng vẫn nhận diện và chấm công được**, có mạng lại thì tự gửi.

```
Máy chấm công (Windows, tối đa khoảng 10 máy)        Máy chủ trung tâm (Docker)
┌──────────────────────────────┐                     ┌──────────────────────────────┐
│ Camera → nhận diện           │                     │ Caddy (HTTPS, cổng 8443)     │
│ Qdrant local: khuôn mặt      │  gửi: đăng ký,      │   └ API (FastAPI)            │
│ SQLite: chấm công + outbox   │  chấm công    ───►  │       ├ PostgreSQL: dữ liệu  │
│ Luồng đồng bộ nền (10 giây)  │  ◄───  nhận: hồ sơ, │       │   gốc                │
└──────────────────────────────┘        phiên làm    └───────┴ Qdrant: tra trùng ───┘
```

## 1. Cài máy chủ

Chọn một máy luôn bật, đặt **IP cố định**, cài Docker Desktop, rồi:

```powershell
cd deployment\central
copy .env.example .env
python -c "import secrets; print(secrets.token_hex(24))"   # chạy hai lần, lấy hai mật khẩu
notepad .env                                               # sửa CENTRAL_HOST và hai mật khẩu
docker compose up -d --build
docker compose ps                                          # cả 4 dịch vụ phải chạy
```

Mở cổng tường lửa (PowerShell quyền Administrator):

```powershell
New-NetFirewallRule -DisplayName "Cham cong trung tam" -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow
```

Lấy chứng chỉ gốc để chép sang từng máy chấm công:

```powershell
docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt central-ca.crt
```

Tạo tài khoản cho từng máy. Token chỉ hiện một lần:

```powershell
docker compose exec api python -m central.cli create-device KIOSK-01 --name "Cong chinh"
docker compose exec api python -m central.cli create-device ADMIN-01 --admin
```

`--admin` thêm quyền vô hiệu hóa nhân viên và xem tình trạng mọi máy.

## 2. Nối một máy chấm công

1. Chép `central-ca.crt` vào `data\config\`.
2. Thêm vào `.env` ở thư mục gốc dự án:

   ```env
   SYNC_ENABLED=true
   SYNC_SERVER_URL=https://192.168.1.10:8443
   SYNC_DEVICE_TOKEN=KIOSK-01.xxxxxxxx
   SYNC_CA_FILE=data/config/central-ca.crt
   ```
3. Cài thêm thư viện và thử kết nối (đóng ứng dụng trước):

   ```powershell
   pip install -r requirements-ui.txt
   python scripts/sync_device.py
   ```
4. Mở `python -m ui.app` và xem trang **Đồng bộ** trong Admin.

## 3. Chuyển dữ liệu đang có

Nhân viên đã đăng ký ở máy được gửi lên ngay lần đồng bộ đầu tiên. Lịch sử chấm công cũ cần chạy riêng:

```powershell
python scripts/migrate_to_central.py          # chỉ kiểm tra
python scripts/migrate_to_central.py --apply  # sao lưu rồi chuyển
```

Nếu cùng một người đã đăng ký cùng mã ở nhiều máy, máy chủ gộp thành một hồ sơ.

## 4. Quy tắc

| Tình huống | Kết quả |
|---|---|
| Check-in máy A, check-out máy B | Một phiên, tính đủ giờ |
| Hai máy offline cùng check-in một người | Giữ lượt sớm nhất, lượt sau ghi là trùng |
| Hai máy offline cùng check-out một người | Giữ lượt sớm nhất, lượt sau vào danh sách cần xem lại |
| Phiên mở quá 12 giờ, sang ngày mới check-in | Phiên cũ tự đóng với 0 giờ |
| Khuôn mặt đã có dưới mã khác | Từ chối, khóa mã đó ở máy vừa đăng ký |
| Mã đã thuộc về người khác | Từ chối, khóa ở máy vừa đăng ký |
| Hai máy cùng thay khuôn mặt một người | Máy gửi trước được nhận, máy sau quay về bản của máy chủ |
| Đồng hồ máy lệch quá 2 phút | Vẫn nhận, giữ nguyên giờ gốc, đánh dấu cần xem lại |

### Các quyết định thiết kế

- **Định danh:** `employee_id` (EMP001) để người đọc, `employee_uuid` là khóa thật. Nhân viên nghỉ rồi thì mã dùng lại được cho người khác mà lịch sử không lẫn.
- **Phiên làm việc tính lại từ sự kiện gốc** theo giờ xảy ra (`central/sessions.py`), nên kết quả không phụ thuộc máy nào gửi trước.
- **Gửi lại không trùng:** mỗi sự kiện có `event_id`, mỗi lần đăng ký có `request_id` cố định theo bộ khuôn mặt.
- **Outbox chấm công** được ghi trong cùng một transaction SQLite với dòng chấm công.
- **Đăng ký không cần bảng outbox riêng:** mỗi vòng, máy so Qdrant local với bảng `sync_employees` để tìm phần chưa gửi. Cách này bắt được cả đăng ký bằng dòng lệnh và trường hợp mất điện giữa chừng.
- **Nhận thay đổi theo con trỏ:** con trỏ chỉ tiến sau khi thay đổi đã ghi xong, nên bị ngắt thì làm lại từ chỗ dở.
- **PostgreSQL là dữ liệu gốc**, Qdrant trung tâm chỉ để tra trùng và dựng lại được bằng `rebuild-index`.
- `RegistrationStatus` (đăng ký tại máy) tách khỏi `RegistrationSyncStatus` (so với máy chủ).

## 5. Kiểm thử

```powershell
docker compose -f deployment/central/docker-compose.test.yml up -d
pip install -r requirements-dev.txt -r requirements-central.txt
$env:CENTRAL_TEST_DSN="postgresql://central:central@127.0.0.1:5433/central"
python -m pytest tests -q
python scripts/acceptance_sync.py
docker compose -f deployment/central/docker-compose.test.yml down
```

`acceptance_sync.py` chạy 10 tiến trình thiết bị độc lập với 10 kịch bản, gồm rút mạng, tắt nóng, khởi động lại máy chủ và 400 bước ngẫu nhiên. Khuôn mặt trong đó là vector tổng hợp: nó kiểm chứng **đồng bộ**, không đo độ chính xác nhận diện.

### Nghiệm thu trên máy thật (ít nhất 2 máy)

- [ ] Đăng ký một người ở máy A, sau khoảng 20 giây máy B nhận ra người đó
- [ ] Check-in ở A, check-out ở B, báo cáo hai máy giống nhau
- [ ] Tắt Wi-Fi máy B, chấm công, bật lại: trang Đồng bộ về 0 chờ gửi
- [ ] Tắt Wi-Fi cả hai, cùng một người check-in ở hai máy, bật lại: chỉ một phiên được tính
- [ ] Rút điện máy B khi đang offline và có chấm công chờ gửi, mở lại: không mất
- [ ] `docker compose restart` trên máy chủ khi đang chấm công
- [ ] Vô hiệu hóa một người từ máy Admin: mọi máy không nhận ra nữa
- [ ] `revoke-device` một máy: máy đó báo sai cấu hình và không gửi được nữa

## 6. Vận hành

```powershell
cd deployment\central
docker compose exec api python -m central.cli list-devices
docker compose exec api python -m central.cli revoke-device KIOSK-03   # máy bị mất
docker compose exec api python -m central.cli rotate-token KIOSK-01    # cấp token mới
docker compose exec -T postgres pg_dump -U central -Fc central -f /tmp/central.dump
docker compose cp postgres:/tmp/central.dump central.dump
```

Chỉ cần sao lưu PostgreSQL. **`docker compose down -v` xóa toàn bộ dữ liệu trung tâm.**

| Hiện tượng | Cách xử lý |
|---|---|
| Mất kết nối | Kiểm tra IP máy chủ, tường lửa cổng 8443, `docker compose ps` |
| Chứng chỉ HTTPS không hợp lệ | Chép lại `central-ca.crt`; `CENTRAL_HOST` phải đúng địa chỉ trong `SYNC_SERVER_URL` |
| Token không hợp lệ | Token sai hoặc đã thu hồi, dùng `rotate-token` |
| Không phải máy chủ đã từng đồng bộ | Máy chủ bị cài lại: `python scripts/sync_device.py --reset-server` |
| Lệch giờ lớn | Bật đồng bộ thời gian trong Windows |

## 7. Giới hạn

- Khi offline, người mới đăng ký chỉ được nhận ra ở máy đã đăng ký.
- Khuôn mặt được mã hóa khi truyền (HTTPS) nhưng chưa mã hóa trên ổ đĩa. Nên bật BitLocker ở máy chủ và các máy chấm công.
- Máy chủ là một máy đơn, chưa có dự phòng. Khi nó hỏng, các máy vẫn chấm công và sẽ gửi bù.
- Mọi máy phải dùng cùng model và nên cùng `SIMILARITY_THRESHOLD`, `MAX_SHIFT_HOURS` với máy chủ.
