# Pipeline cơ bản: Phát hiện và định vị vật thể lạ trong chai nước

## 1. Mục tiêu

Xây dựng pipeline computer vision để phát hiện **vật thể lạ bên trong chai nước đang di chuyển trên băng chuyền**.

Yêu cầu:

- Chai nước trong suốt.
- Chất lỏng trong suốt nhưng có màu.
- Dataset gồm các trường hợp dị vật như:
  - sợi chỉ
  - miếng nhựa cùng màu với chất lỏng
  - giấy
- Không cần phân loại dị vật thành thread/plastic/paper.
- Tuy nhiên **phải xác định được vị trí của dị vật**, ví dụ bằng bounding box hoặc contour.
- Chai bị móp, xước, thay đổi ánh sáng hoặc các khuyết điểm bên ngoài **không được coi là dị vật**.
- Chai đang chuyển động trên băng chuyền.
- Hiện tại đã có bước detect chai bằng frame subtraction.

---

# 2. Ý tưởng tổng thể

Không sử dụng object detection kiểu YOLO làm phương pháp chính.

Sử dụng:

```text
Video / Frame
    ↓
Bottle Detection
    ↓
Bottle ROI
    ↓
Bottle Alignment
    ↓
Liquid Region Mask
    ↓
Anomaly Detection
    ↓
Anomaly Map
    ↓
Threshold
    ↓
Connected Components / Contours
    ↓
Foreign Object Localization
    ↓
Normal / Foreign Object + Bounding Box
```

Mục tiêu của model là học đặc trưng của **chai bình thường**, sau đó phát hiện những vùng khác biệt bất thường bên trong vùng chất lỏng.

---

# 3. Giai đoạn 1 — Detect chai

Đã có phương pháp frame subtraction để xác định vị trí chai.

Output mong muốn:

```python
x1, y1, x2, y2
```

Sau đó crop:

```python
bottle = frame[y1:y2, x1:x2]
```

Không đưa toàn bộ frame vào anomaly detection.

---

# 4. Giai đoạn 2 — Chuẩn hóa chai

Do chai có thể xuất hiện ở vị trí hoặc góc hơi khác nhau giữa các frame, cần đưa ROI về cùng hệ tọa độ.

Các bước cơ bản:

1. Resize về kích thước cố định, ví dụ:
   - 224 × 224
   - hoặc 256 × 256

2. Nếu cần, thực hiện geometric alignment / perspective transformation.

Mục tiêu:

```text
Bottle A             Bottle B

   /\                   /\
  /  \                 /  \
 |    |               |    |
 |    |      →        |    |
 |____|               |____|
```

Các chai sau alignment phải có vùng chất lỏng nằm gần cùng vị trí.

---

# 5. Giai đoạn 3 — Xác định Liquid ROI

Đây là bước rất quan trọng.

Không nên để anomaly detection phân tích toàn bộ chai vì:

- vết xước trên thành chai có thể bị coi là anomaly
- chai móp có thể bị coi là anomaly
- nắp chai có thể tạo anomaly
- đáy chai có hình dạng phức tạp
- reflection của chai có thể gây false positive

Do đó cần tạo mask chỉ tập trung vào vùng chất lỏng.

Ví dụ:

```text
        ┌─────────────┐
        │     CAP     │ ← ignore
        ├─────────────┤
        │             │
        │   LIQUID    │ ← analyze
        │             │
        │             │
        ├─────────────┤
        │    BASE     │ ← ignore
        └─────────────┘
```

### Phiên bản baseline

Chưa cần segmentation phức tạp.

Có thể tạo polygon/rectangle mask thủ công dựa trên geometry của chai:

```python
mask = np.zeros((H, W), dtype=np.uint8)

# chỉ giữ vùng chất lỏng
mask[y_liquid_top:y_liquid_bottom,
     x_left:x_right] = 1
```

Sau khi pipeline chạy ổn định mới nghiên cứu cách tự động xác định liquid region.

---

# 6. Giai đoạn 4 — Chuẩn bị dataset

## Train

Ưu tiên chỉ sử dụng **chai không có dị vật**.

Ví dụ:

```text
dataset/
├── train/
│   └── normal/
│       ├── 0001.jpg
│       ├── 0002.jpg
│       ├── 0003.jpg
│       └── ...
│
├── test/
│   ├── normal/
│   └── anomaly/
│       ├── thread/
│       ├── plastic/
│       └── paper/
```

Quan trọng:

Các trường hợp sau nên xuất hiện trong `train/normal` nếu chúng được phép tồn tại trong sản phẩm:

- chai hơi móp
- chai có vết xước
- reflection khác nhau
- ánh sáng khác nhau
- bọt khí bình thường
- thay đổi nhỏ về hình dạng chai

Mục đích là để model học rằng những yếu tố này **không phải foreign object**.

---

# 7. Giai đoạn 5 — Baseline Anomaly Detection

Bắt đầu với một model anomaly detection có khả năng tạo anomaly map.

Ưu tiên thử:

1. PatchCore
2. PaDiM

Không cần bắt đầu với model quá phức tạp.

Input:

```text
Liquid ROI
```

Output:

```text
anomaly_score
+
anomaly_map
```

Ví dụ:

```text
Normal bottle:

anomaly_score = 0.08


Bottle with foreign object:

anomaly_score = 0.91
```

---

# 8. Giai đoạn 6 — Anomaly Localization

Anomaly score chỉ cho biết toàn bộ ảnh có bất thường hay không.

Nhưng yêu cầu của bài toán là phải biết **dị vật nằm ở đâu**.

Do đó cần sử dụng `anomaly_map`.

Ví dụ:

```text
Anomaly map

0.01 0.02 0.01 0.02
0.03 0.05 0.02 0.04
0.02 0.91 0.88 0.04
0.01 0.86 0.92 0.03
```

Threshold:

```python
binary_map = anomaly_map > threshold
```

Sau đó sử dụng:

```text
Binary anomaly map
        ↓
Morphological opening/closing
        ↓
Connected Components
        ↓
Contour
        ↓
Bounding Box
```

Output:

```python
{
    "is_foreign_object": True,
    "bbox": [x1, y1, x2, y2],
    "score": 0.91
}
```

---

# 9. Giai đoạn 7 — Loại bỏ false positive

Đây là phần rất quan trọng của bài toán.

Không được mặc định:

```text
Anomaly = Foreign Object
```

Cần giới hạn anomaly bằng nhiều điều kiện.

## 9.1. Liquid mask

Chỉ chấp nhận anomaly nằm trong vùng chất lỏng:

```python
anomaly = anomaly & liquid_mask
```

Như vậy các anomaly ở:

- thành chai
- nắp
- đáy

sẽ bị loại.

## 9.2. Kích thước

Loại bỏ vùng quá nhỏ:

```text
component_area < MIN_AREA
```

## 9.3. Temporal consistency

Vì chai đang di chuyển trên băng chuyền, không nên quyết định dựa trên đúng một frame.

Theo dõi anomaly qua một số frame liên tiếp:

```text
Frame t       → anomaly
Frame t+1     → anomaly
Frame t+2     → anomaly
```

Nếu anomaly chỉ xuất hiện 1 frame thì có thể là noise/reflection.

Có thể yêu cầu:

```text
anomaly detected in >= N consecutive frames
```

trước khi kết luận có dị vật.

---

# 10. Giai đoạn 8 — Temporal Processing

Pipeline thực tế:

```text
Frame t
   ↓
Detect bottle
   ↓
Crop + Align
   ↓
Liquid Mask
   ↓
Anomaly Detection
   ↓
Anomaly Map
   ↓
Localization
   ↓
Temporal Tracking
   ↓
Final Decision
```

Không cần object tracking phức tạp ở baseline.

Có thể bắt đầu bằng việc liên kết anomaly giữa các frame dựa trên IoU của bounding box.

---

# 11. Baseline không dùng Deep Learning

Trước khi dùng PatchCore/PaDiM, nên xây một baseline đơn giản để có cơ sở so sánh.

Pipeline:

```text
Normal Bottle Template
        ↓
Current Bottle
        ↓
Absolute Difference
        ↓
Liquid Mask
        ↓
Threshold
        ↓
Morphology
        ↓
Connected Components
        ↓
Bounding Box
```

Ví dụ:

```python
diff = cv2.absdiff(current, normal_template)

gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

_, binary = cv2.threshold(
    gray,
    threshold,
    255,
    cv2.THRESH_BINARY
)
```

Baseline này có thể yếu khi ánh sáng thay đổi, nhưng rất hữu ích để:

- kiểm tra dataset
- kiểm tra ROI
- kiểm tra khả năng localization
- làm baseline cho báo cáo nghiên cứu

---

# 12. Thứ tự triển khai

Không triển khai tất cả cùng lúc.

## Phase 1

Làm pipeline:

```text
Video
 ↓
Bottle detection
 ↓
Crop
 ↓
Liquid mask
 ↓
Visualization
```

Mục tiêu: kiểm tra ROI có chính xác hay không.

## Phase 2

Làm baseline:

```text
Normal template
 ↓
Difference
 ↓
Threshold
 ↓
Bounding box
```

Mục tiêu: xác định bài toán có thể giải bằng visual difference hay không.

## Phase 3

Thử:

```text
PatchCore
```

Input chỉ là liquid ROI.

Output:

```text
anomaly score
anomaly map
```

## Phase 4

Thêm localization:

```text
Anomaly map
 ↓
Threshold
 ↓
Morphology
 ↓
Connected components
 ↓
Bounding box
```

## Phase 5

Thêm temporal consistency:

```text
Frame t
Frame t+1
Frame t+2
       ↓
Anomaly tracking
       ↓
Final decision
```

---

# 13. Các metric cần đánh giá

Không chỉ dùng Accuracy.

Cần đánh giá:

### Image-level

- Precision
- Recall
- F1-score
- AUROC nếu phù hợp

### Localization

Nếu có ground-truth bounding box/mask cho test set:

- IoU
- Detection Recall
- Localization accuracy

### Production-oriented

- False Positive Rate
- False Negative Rate
- FPS
- Latency per bottle

Đặc biệt chú ý **False Negative**, vì bỏ sót dị vật là lỗi quan trọng.

---

# 14. Dataset annotation

Mặc dù không cần bounding box để train PatchCore/PaDiM, nên tạo một test set có annotation vị trí dị vật.

Ví dụ:

```text
test/
├── normal/
└── anomaly/
    ├── thread/
    │   ├── 001.jpg
    │   └── 002.jpg
    ├── plastic/
    └── paper/
```

Annotation có thể là:

```text
image_id
x1
y1
x2
y2
```

hoặc segmentation mask.

Các annotation này chỉ dùng để **đánh giá localization**, không nhất thiết dùng để train anomaly model.

---

# 15. Các vấn đề cần đặc biệt kiểm tra

Pipeline cần test riêng các trường hợp:

### Bottle defects

- chai móp
- chai xước
- chai méo
- nếp gấp
- đáy chai bất thường

Expected:

```text
Normal
```

### Liquid artifacts

- bọt khí
- reflection
- gợn chất lỏng
- thay đổi màu nhẹ

Expected:

```text
Normal
```

### Foreign objects

- thread
- paper
- transparent plastic
- plastic cùng màu liquid
- dị vật nhỏ
- dị vật nằm sát thành chai

Expected:

```text
Foreign Object + Localization
```

---

# 16. Kết quả mong muốn

Pipeline cuối cùng cần trả về:

```python
{
    "foreign_object": True,
    "confidence": 0.91,
    "bbox": [x1, y1, x2, y2]
}
```

Không cần:

```python
"class": "thread"
```

vì mục tiêu hiện tại không phải classification.

---

# 17. Kiến trúc baseline đề xuất

```text
                  CAMERA
                     │
                     ↓
              Frame subtraction
                     │
                     ↓
               Bottle detection
                     │
                     ↓
                Bottle ROI
                     │
                     ↓
                Alignment
                     │
                     ↓
              Liquid Region Mask
                     │
                     ↓
              ┌──────┴──────┐
              │             │
              ↓             ↓
       Difference CV     PatchCore
              │             │
              └──────┬──────┘
                     ↓
                Anomaly Map
                     ↓
              Mask + Threshold
                     ↓
             Morphology / CC
                     ↓
               Bounding Box
                     ↓
             Temporal Filtering
                     ↓
          Foreign Object / Normal
```

# 18. Việc cần làm ngay

Không cần triển khai toàn bộ pipeline ngay.

Hãy làm theo đúng thứ tự:

1. **Visualize bottle ROI**
2. **Tạo liquid mask**
3. **Kiểm tra mask trên nhiều chai**
4. **Implement normal-template difference**
5. **Visualize difference map**
6. **Thử PatchCore**
7. **Lấy anomaly map**
8. **Convert anomaly map → bounding box**
9. **Thêm temporal consistency**
10. **Đánh giá false positive trên chai móp/xước**

## Nguyên tắc quan trọng

> **Model không cần biết dị vật là thread, plastic hay paper. Model chỉ cần phát hiện vùng bên trong liquid region khác với normal pattern và trả về vị trí vùng bất thường.**

Đây là baseline đầu tiên. Sau khi baseline hoạt động, mới tối ưu các vấn đề khó như reflection, transparency, bottle deformation và very-small foreign objects.
