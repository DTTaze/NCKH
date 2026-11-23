# THÔNG SỐ BỐ TRÍ CAMERA THU THẬP DATASET – CHAI STING ĐỎ

**Ngày cập nhật:** 23/11/2026  
**Đơn vị chiều dài:** centimet (cm)  
**Mục đích:** Thống nhất cấu hình hình học, hướng quan sát và thông số ghi hình để phục vụ xử lý dữ liệu và xây dựng báo cáo nghiên cứu.

## 1. Đặc điểm đối tượng

| Thuộc tính | Giá trị |
|---|---|
| Đối tượng | Nước tăng lực Sting hương dâu 330ml |
| Chiều cao chai | 22 cm |
| Độ cao mực chất lỏng tính từ đáy | 16 cm |
| Đường kính thân chai lớn nhất | 5 cm |
| Hình dạng | Gần hình trụ; thân có các đường cong và gân định hình, không có đường kính cố định trên toàn chiều cao |
| Tư thế ghi hình | Chai đứng thẳng trên băng chuyền |

Trong các phép tính hình học sơ bộ, có thể xấp xỉ thân chai bằng hình trụ đường kính 5 cm.

## 2. Hệ tọa độ và hướng di chuyển

Gốc tọa độ **O(0, 0, 0)** nằm tại tâm đáy chai ở vị trí tham chiếu trên mặt băng chuyền.

- **Ox:** Song song hướng băng chuyền, chiều dương **từ trái sang phải** trên sơ đồ.
- **Oy:** Vuông góc với Ox trên mặt phẳng băng chuyền, chiều dương **từ trên xuống dưới khi vẽ mặt bằng**; tương ứng **từ phía trước về phía sau** theo quy ước vị trí quan sát.
- **Oz:** Thẳng đứng, chiều dương hướng từ mặt băng chuyền lên trên.
- **Hướng chuyển động của băng chuyền:** **Từ phải sang trái**, tức theo **chiều âm Ox (−Ox)**.

Các điểm tham chiếu trên trục chai:

| Ký hiệu | Tọa độ (cm) | Ý nghĩa |
|---|---|---|
| O | (0, 0, 0) | Tâm đáy chai |
| B | (0, 0, 11) | Điểm giữa thân chai theo chiều cao (điểm nhắm quy ước của hai camera ngang) |
| S | (0, 0, 16) | Tâm bề mặt chất lỏng |
| T | (0, 0, 22) | Tâm mặt phẳng đỉnh chai |

### Sơ đồ mặt bằng (nhìn từ trên xuống)

```text
                    PHÍA TRƯỚC (−Oy)
                           ↑
                           │
                           │
         TRÁI (−Ox) ←───── O ─────→ PHẢI (+Ox)
                  Băng chuyền: ←
                           │
                           │
                       ● Camera 2
                         (0, +30)
                           │
                           ↓  (+Oy)
          ● Camera 3                 ● Camera 4
          (−20, +50)                (+20, +50)

                     PHÍA SAU (+Oy)
```

*Sơ đồ chỉ thể hiện hai tọa độ x, y và không theo tỷ lệ. Camera 1 nằm thẳng trên O theo phương Oz; độ cao của các camera được thể hiện trong bảng cấu hình.*

Vì băng chuyền chuyển động theo −Ox, **Camera 4 (x = +20)** nằm ở phía thượng lưu, nơi chai đi qua trước; còn **Camera 3 (x = −20)** nằm ở phía hạ lưu, nơi chai đi qua sau. Cả Camera 2, 3 và 4 đều nằm **phía sau** theo quy ước +Oy và được thể hiện **bên dưới O** trên sơ đồ mặt bằng.

Tọa độ của mỗi camera được xác định theo **tâm quang học của ống kính**, không phải tâm thân máy hoặc vị trí chân gá, và đo tương đối so với O ở vị trí tham chiếu. Khi chai chuyển động, tâm đáy chai cũng thay đổi theo thời gian dọc theo −Ox.

## 3. Cấu hình ghi hình chung

| Thông số | Giá trị |
|---|---|
| Camera chính | 48 MP |
| Tiêu cự quy đổi ở mức 1× | 26 mm (tương đương hệ 35 mm) |
| Khẩu độ camera chính | f/1.6 |
| Độ phân giải video sử dụng làm cấu hình tham chiếu | 4K UHD: 2160 × 3840 pixel (khung dọc); 3840 × 2160 pixel (khung ngang) |
| Tỷ lệ khung hình tham chiếu | 9:16 (quay dọc); 16:9 (quay ngang) |
| Hướng đặt máy khi ghi hình | Camera 1 và 2: quay dọc; Camera 3 và 4: quay ngang |
| Các mức thu phóng trong bố trí | 1×; 1,5×; 2,2× |
| Tốc độ ghi hình | 60 FPS |
| Mã hóa video | HEVC / H.265 |
| Phương thức thu thập 4 góc | Quay tuần tự theo từng góc, không ghi đồng thời do chưa đủ thiết bị camera |
| Bố trí chiếu sáng | Đèn nền ánh sáng trắng đặt phía sau chai, cách chai 10 cm |

Kích thước pixel được nêu theo **hướng hiển thị của video** (rộng × cao). Hướng quay dọc hoặc ngang không làm thay đổi tọa độ và hướng trục ngắm của camera.

Bốn góc quan sát được **ghi hình tuần tự qua các lượt quay riêng** do số lượng thiết bị camera hiện có chưa đủ để ghi đồng thời. Các nhóm video vì vậy **không đồng bộ theo thời gian của cùng một lượt chai di chuyển**.

Nguồn chiếu sáng là **đèn nền ánh sáng trắng**, bố trí **phía sau chai, cách chai 10 cm**.

Các góc nhìn và vùng quan sát trong tài liệu được **ước lượng từ tiêu cự quy đổi** theo mô hình hình học lý tưởng; tiêu cự quy đổi không phải tiêu cự vật lý của ống kính.

## 4. Bố trí và thông số từng góc quay

### 4.1. Camera 1 – Góc từ trên xuống (Top View)

- **Tọa độ:** `C1 = (0, 0, 25)` cm.
- **Độ cao:** 25 cm so với mặt băng chuyền.
- **Hướng nhìn:** Thẳng đứng xuống trục tâm chai (theo −Oz).
- **Điểm ngắm tham chiếu:** `S = (0, 0, 16)` cm.
- **Thu phóng:** 1×.
- **Hướng khung hình:** Quay dọc (portrait, 9:16).
- **Độ phân giải hiển thị:** 2160 × 3840 pixel (4K dọc).
- **Lấy nét:** Khóa lấy nét tại **vùng đáy chai** trong quá trình ghi hình.
- **Góc trục nhìn so với phương thẳng đứng:** 0°.
- **Khoảng cách đến bề mặt chất lỏng:** 9 cm.
- **Khoảng cách theo phương đứng đến đỉnh chai:** 3 cm.
- **Tiêu cự quy đổi để tính gần đúng:** 26 mm.
- **Góc nhìn ước lượng theo khung dọc:** 42,6° ngang × 69,4° dọc.
- **Vùng nhìn lý thuyết tại độ cao mực nước (rộng × cao):** 7,01 × 12,46 cm.
- **Vùng nhìn lý thuyết tại đỉnh chai (rộng × cao):** 2,34 × 4,15 cm.

Camera 1 có trục quan sát thẳng đứng dọc tâm chai và **khóa lấy nét tại đáy chai**. Điểm `S` được sử dụng làm mốc hình học để tính khoảng cách đến mặt nước, không phải vị trí khóa lấy nét.

### 4.2. Camera 2 – Góc nghiêng hướng vào mặt nước (Oblique View)

- **Tọa độ:** `C2 = (0, 30, 30)` cm.
- **Độ cao:** 30 cm so với mặt băng chuyền.
- **Khoảng cách ngang từ hình chiếu camera đến O:** 30 cm theo +Oy.
- **Điểm ngắm:** `S = (0, 0, 16)` cm (tâm bề mặt chất lỏng).
- **Thu phóng:** 2,2×.
- **Hướng khung hình:** Quay dọc (portrait, 9:16).
- **Độ phân giải hiển thị:** 2160 × 3840 pixel (4K dọc).
- **Vectơ hướng ngắm:** `(0, −30, −14)`.
- **Khoảng cách từ camera đến điểm ngắm:** 33,11 cm.
- **Góc nhìn chúi xuống so với phương ngang:** **25,02°**.
- **Góc giữa hướng nhìn và phương thẳng đứng:** **64,98° (xấp xỉ 65°)**.
- **Tiêu cự quy đổi để tính gần đúng:** 57,2 mm.
- **Góc nhìn ước lượng theo khung dọc:** 20,1° ngang × 34,9° dọc.
- **Vùng nhìn lý thuyết tại mặt phẳng vuông góc với trục ngắm qua S (rộng × cao):** 11,72 × 20,84 cm.

Góc nghiêng **65° so với phương thẳng đứng** là giá trị tương ứng với tọa độ và điểm ngắm đã xác định. Camera nhìn từ **phía sau** (+Oy) về tâm mặt nước, theo hướng −Oy và chúi xuống. Do góc quan sát xiên, miệng chai hoặc nắp chai có thể che khuất một phần mặt nước.

### 4.3. Camera 3 – Góc ngang thứ nhất (Side View 1)

- **Tọa độ:** `C3 = (−20, 50, 3)` cm.
- **Vị trí trên mặt bằng:** Lệch trái 20 cm và ở phía sau 50 cm so với O.
- **Độ cao:** 3 cm so với băng chuyền.
- **Điểm ngắm tham chiếu:** `B = (0, 0, 11)` cm.
- **Thu phóng:** 1,5×.
- **Hướng khung hình:** Quay ngang (landscape, 16:9).
- **Độ phân giải hiển thị:** 3840 × 2160 pixel (4K ngang).
- **Vectơ hướng ngắm:** `(20, −50, 8)`.
- **Khoảng cách ngang đến tâm chai:** 53,85 cm.
- **Khoảng cách không gian đến điểm ngắm:** 54,44 cm.
- **Góc ngẩng so với mặt phẳng ngang:** 8,45°.
- **Góc lệch phương vị so với hướng −Oy:** 21,80° về phía +Ox.
- **Tiêu cự quy đổi để tính gần đúng:** 39 mm.
- **Góc nhìn ước lượng:** 49,6° ngang × 29,1° dọc.
- **Vùng nhìn lý thuyết tại mặt phẳng vuông góc với trục ngắm qua B:** 50,25 × 28,27 cm.

Camera được bố trí để quan sát thân và khu vực đáy chai từ góc xiên ngang. Vì tâm camera cao 3 cm nhưng nhắm lên điểm có độ cao 11 cm, trục nhìn **ngẩng lên khoảng 8,45°**, không hoàn toàn nằm ngang.

### 4.4. Camera 4 – Góc ngang thứ hai (Side View 2)

- **Tọa độ:** `C4 = (20, 50, 3)` cm.
- **Vị trí trên mặt bằng:** Lệch phải 20 cm và ở phía sau 50 cm so với O.
- **Độ cao:** 3 cm so với băng chuyền.
- **Điểm ngắm tham chiếu:** `B = (0, 0, 11)` cm.
- **Thu phóng:** 1,5× (tương tự Camera 3).
- **Hướng khung hình:** Quay ngang (landscape, 16:9).
- **Độ phân giải hiển thị:** 3840 × 2160 pixel (4K ngang).
- **Vectơ hướng ngắm:** `(−20, −50, 8)`.
- **Khoảng cách ngang đến tâm chai:** 53,85 cm.
- **Khoảng cách không gian đến điểm ngắm:** 54,44 cm.
- **Góc ngẩng so với mặt phẳng ngang:** 8,45°.
- **Góc lệch phương vị so với hướng −Oy:** 21,80° về phía −Ox.
- **Tiêu cự quy đổi để tính gần đúng:** 39 mm.
- **Góc nhìn ước lượng:** 49,6° ngang × 29,1° dọc.
- **Vùng nhìn lý thuyết:** 50,25 × 28,27 cm.

Camera 3 và Camera 4 nằm đối xứng nhau qua mặt phẳng Oyz, cùng ở phía sau băng chuyền. Góc giữa hai hướng quan sát 3D khi cùng ngắm B là **43,11°**; nếu chỉ xét hình chiếu lên mặt phẳng ngang, độ lệch phương vị là **43,60°**.

## 5. Bảng tổng hợp vị trí và hướng quan sát

| Camera | Tọa độ (cm) | Điểm ngắm (cm) | Khoảng cách đến điểm ngắm | Hướng quan sát | Khung hình | Zoom |
|---|---|---|---:|---|---|---:|
| 1 – Top View | (0, 0, 25) | (0, 0, 16) | 9,00 cm | Thẳng xuống, 0° so với phương đứng | Dọc (9:16) | 1× |
| 2 – Oblique View | (0, 30, 30) | (0, 0, 16) | 33,11 cm | Chúi 25,02° so với ngang; 64,98° so với đứng | Dọc (9:16) | 2,2× |
| 3 – Side View 1 | (−20, 50, 3) | (0, 0, 11) | 54,44 cm | Ngẩng 8,45° so với ngang | Ngang (16:9) | 1,5× |
| 4 – Side View 2 | (20, 50, 3) | (0, 0, 11) | 54,44 cm | Ngẩng 8,45° so với ngang | Ngang (16:9) | 1,5× |

## 6. Bảng tổng hợp thông số quang học và vùng nhìn ước lượng

| Camera / mặt phẳng tham chiếu | Khung hình | Tiêu cự quy đổi dùng để ước lượng | Góc nhìn ngang × dọc | Khoảng cách | Vùng nhìn lý thuyết (rộng × cao) |
|---|---|---:|---|---:|---:|
| Camera 1 / mặt nước | Dọc | 26,0 mm | 42,6° × 69,4° | 9,00 cm | 7,01 × 12,46 cm |
| Camera 1 / đỉnh chai | Dọc | 26,0 mm | 42,6° × 69,4° | 3,00 cm | 2,34 × 4,15 cm |
| Camera 2 / mặt phẳng vuông góc hướng ngắm | Dọc | 57,2 mm | 20,1° × 34,9° | 33,11 cm | 11,72 × 20,84 cm |
| Camera 3 / mặt phẳng vuông góc hướng ngắm | Ngang | 39,0 mm | 49,6° × 29,1° | 54,44 cm | 50,25 × 28,27 cm |
| Camera 4 / mặt phẳng vuông góc hướng ngắm | Ngang | 39,0 mm | 49,6° × 29,1° | 54,44 cm | 50,25 × 28,27 cm |

Các kích thước vùng nhìn trong bảng là **giá trị ước lượng hình học trên mặt phẳng vuông góc với hướng ngắm**, không phải kích thước ROI. Với Camera 1, mặt phẳng tham chiếu song song với bề mặt chất lỏng.

## 7. Công thức tính hình học

Với tọa độ camera `C = (xc, yc, zc)` và điểm ngắm `P = (xp, yp, zp)`:

**Khoảng cách không gian:**

```text
d = sqrt((xp - xc)^2 + (yp - yc)^2 + (zp - zc)^2)
```

**Khoảng cách nằm ngang:**

```text
r = sqrt((xp - xc)^2 + (yp - yc)^2)
```

**Góc ngẩng/chúi so với phương ngang:**

```text
alpha = atan2(zp - zc, r)
```

`alpha > 0`: ngẩng lên; `alpha < 0`: chúi xuống.

**Ước lượng góc nhìn theo hướng đặt khung hình:**

```text
f_eq ≈ 26 × zoom                        (mm)
FOV_dài ≈ 2 × atan(36 / (2 × f_eq))
FOV_ngắn ≈ 2 × atan(20.25 / (2 × f_eq))

Quay ngang (16:9): HFOV = FOV_dài;  VFOV = FOV_ngắn
Quay dọc  (9:16): HFOV = FOV_ngắn; VFOV = FOV_dài
```

**Ước lượng vùng nhìn trên mặt phẳng vuông góc trục ngắm, cách camera `d` cm:**

```text
W ≈ 2 × d × tan(HFOV / 2)
H ≈ 2 × d × tan(VFOV / 2)
```

Các công thức trên mô tả mô hình hình học dùng để **ước lượng góc nhìn và vùng nhìn**. Hướng quay dọc/ngang hoán đổi chiều rộng và chiều cao khung hình, không làm thay đổi tọa độ hay góc ngắm trong không gian.

