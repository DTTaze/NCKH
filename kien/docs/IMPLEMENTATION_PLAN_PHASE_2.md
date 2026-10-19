# Phase 2 — Dataset canonical và baseline CV / PaDiM

Tài liệu giao việc cho Gemini. Đường dẫn trong tài liệu tính từ `NCKH/` (thư mục chứa `kien/`, `src/`, `docs/`).

## 1. Mục tiêu và phạm vi

Triển khai pipeline tái lập được để lấy đầu ra Phase 1, xây dataset canonical, fit hai baseline độc lập (CV và PaDiM), hiệu chỉnh ngưỡng trên normal validation và đánh giá trên dữ liệu giữ riêng.

Mục tiêu ứng dụng: phát hiện/định vị dị vật trong chất lỏng khi chai chạy qua băng chuyền. Không dự đoán loại dị vật. Tên category chỉ dùng quản lý dữ liệu và phân tích kết quả.

Phase 2 kết thúc bằng bảng so sánh CV-only và PaDiM-only, heatmap, candidate components, score theo frame và theo lượt chai. Fusion và tracking dị vật đầy đủ thuộc Phase 3/4. Temporal difference của CV được phép dùng ở Phase 2 nhưng không tự coi một blob là track đã xác nhận.

## 2. Những gì đang có trong repository

- `kien/notebooks/01_dynamic_liquid_roi_phase1.ipynb`: chứa preprocessing, tracker chai và xuất dữ liệu.
- `kien/output/phase1_preprocessing_new_data/reports/phase1_config.json`: cấu hình thực tế, canonical bottle 256 × 512 (width × height).
- `kien/output/phase1_preprocessing_new_data/reports/*_frames.jsonl`: metadata theo frame.
- `kien/output/phase1_preprocessing_new_data/reports/roi_stability_by_video.json`: thống kê theo video.
- `kien/output/phase1_preprocessing_new_data/canonical_liquid_roi/<category>/<video_stem>/bottle_XXXX/frame_XXXXXX.png`: ROI normal.
- Cùng thư mục bottle, `artifacts/` có `frame_XXXXXX_canonical_bottle.png`, `frame_XXXXXX_canonical_bottle_mask.png`, `frame_XXXXXX_liquid_valid_mask.png`, `frame_XXXXXX_liquid_weight_mask.npz`. NPZ lưu key `weight`.
- `kien/src/padim.py`: ResNet18 pretrained, layer1/2/3, chọn 100 chiều, covariance cộng epsilon, pseudoinverse, score max, mặc định resize 224 × 224 và blur sigma 4.
- `kien/src/baseline_cv.py`, `kien/src/dl_pipeline.py`: pipeline cũ; chỉ tái sử dụng phần phù hợp sau khi đọc code.

Đặc điểm cần xử lý: notebook Phase 1 chỉ lưu ROI khi `quality_ok` và video normal. Video abnormal đã có report/debug nhưng chưa chắc có ROI lưu trên đĩa. Các đường dẫn/config cũ trong notebook deep learning không đại diện cho dataset mới.

## 3. Ràng buộc triển khai

1. Đọc `AGENTS.md` nếu có và kiểm tra code/dữ liệu thực tế trước khi sửa. Không ghi đè notebook/kết quả cũ.
2. Triển khai Python modules và CLI làm nguồn code chính; notebook Phase 2 chỉ gọi module, hiển thị và điều phối.
3. Khóa preprocessing/config giữa train, calibration và test; lưu fingerprint. Không điều chỉnh ROI riêng để một category cho kết quả đẹp hơn.
4. Bỏ qua thư mục `Trên xuống` ngay tại bước discovery bằng prune; không đưa vào dataset nhìn ngang.
5. Dùng đường dẫn cấu hình được, hỗ trợ Unicode Windows qua `imdecode`/`imencode` nếu OpenCV đọc/ghi ảnh trực tiếp thất bại.
6. Model fit/reference chỉ dùng normal train. Normal calibration dùng chọn ngưỡng. Test chỉ dùng đánh giá sau khi khóa tham số.
7. Thiếu dữ liệu/nhãn phải báo rõ; không tự sinh số đo, xác suất confidence hay mask ground truth.

## 4. Mốc A — Audit và tái sử dụng Phase 1

### A1. Inventory

Xuất `dataset_audit.json` và bảng theo video: category, video ID, số frame, accepted frames, số ROI/mask/weight thực có, shape/dtype, thời gian và config hash.

Kiểm tra các vấn đề:

- Metadata phải khớp ảnh bằng `(video_id, bottle_id, frame_idx)`, không chỉ stem hoặc bottle ID.
- `quality_ok=true` không tự chứng minh alignment tốt. Xem representative debug từ nhiều video normal, tốc độ và pose khác nhau.
- `std(center_x)` trong ảnh gốc bao gồm chuyển động băng chuyền; không dùng làm jitter căn chỉnh. Residual pose và khác biệt canonical giúp chẩn đoán nhưng cũng không thay ground truth.
- Báo cáo hiện tại có video normal mà alignment error không giảm so với bbox crop. Ghi nhận và kiểm tra trực quan, không kết luận Phase 1 đã đạt chỉ từ report.
- Segmenter hiện tại dùng màu đỏ/cam và convex hull: bộ này là thử nghiệm trên nước có màu. Chưa chứng minh preprocessing hoặc detector áp dụng được nước hoàn toàn trong.

### A2. Export adapter

Tách/reuse các định nghĩa cần thiết từ notebook Phase 1 sang `kien/src/phase1/adapter.py`. Tránh import bằng cách execute toàn notebook vì notebook đang bật batch chạy đủ video.

Adapter phải tái tạo ảnh/mask/metadata tương đương Phase 1 ở cùng frame và config. Kiểm chứng trên ít nhất một đoạn ngắn normal và abnormal.

Export tất cả vai trò đã chọn vào thư mục Phase 2 riêng. Không thay điều kiện normal trong notebook rồi chạy lại ghi đè output Phase 1. Lưu ảnh PNG và weight float32; không huấn luyện từ MP4 debug hoặc MP4 có overlay/compression.

### A3. Chốt vai trò nhãn

Tạo bảng role mapping có trạng thái `confirmed` hoặc `pending`:

- `bình thường`: normal nếu người thu thập xác nhận không có dị vật.
- `nhỏ đỏ`, `PET+nhiều dị vật`, `vật thể đen`: ứng viên positive; xác minh theo video.
- `thành chai`: cần phân biệt dị vật thực nằm sát thành (positive), lỗi/chi tiết trên thành chai (hard negative), và trường hợp chưa rõ (unknown).

Không lấy cờ `normal=false` của Phase 1 làm ground truth anomaly. Video pending vẫn có thể xuất heatmap, nhưng không tham gia metrics có nhãn hoặc fit.

## 5. Mốc B — Manifest và chia dữ liệu

### B1. Manifest contract

Một dòng JSONL ứng với một frame, tối thiểu:

```json
{
  "sample_id": "unique_id",
  "video_id": "relative_path_hash",
  "video_relpath": "bình thường/IMG_0937.MOV",
  "bottle_id": 1,
  "group_id": "session_or_physical_bottle_group",
  "category": "bình thường",
  "label": "normal",
  "label_status": "confirmed",
  "split": "train_normal",
  "frame_idx": 80,
  "timestamp_ms": 1333.3,
  "quality_ok": true,
  "roi_path": "relative/path.png",
  "valid_mask_path": "relative/mask.png",
  "weight_path": "relative/weight.npz",
  "preprocessing_hash": "sha256",
  "source_fps": 60.0
}
```

Đây là schema minh họa, không phải nhãn/giá trị để copy vào dữ liệu. Paths tính từ dataset root được ghi trong metadata chung. Kiểm tra ảnh BGR uint8, mask nhị phân, weight float32 hữu hạn trong [0,1], cùng H × W. Weight ngoài valid mask phải bằng 0. Khi thiếu artifact, dừng với lỗi có sample ID hoặc xuất rejection report; không thay bằng mask toàn 1.

### B2. Split theo nhóm

Mặc định nếu xác nhận 20 normal video độc lập: 12 train, 4 calibration, 4 normal test, seed 42. Danh sách thực tế được lưu vào `splits.json` trước fit.

Nếu nhiều video cùng chai vật lý hoặc cùng session có tương quan mạnh, group theo thông tin đó trước; một group chỉ thuộc một split. Nếu không có thông tin session/chai vật lý, group theo video và ghi giới hạn đánh giá. Không tách bottle ID của cùng video sang split khác.

Positive confirmed dành cho test. Nếu muốn dùng anomaly development để chọn pooling/tham số thì tách development/test theo group trước; không xem test rồi thay cấu hình. Unknown có split `unlabeled_review`.

Nếu dữ liệu ít, dùng leave-one-group-out cho normal với fold rõ ràng và báo pilot; không gán nhãn performance đã tổng quát hóa.

### B3. Sampling

Fit train lấy mẫu theo timestamp, khởi đầu 100 ms giữa hai frame, tối đa 40 frame/video. Calibration/test giữ mọi frame hợp lệ để xem false alarms và tổng hợp theo lượt chai.

Không để video dài chi phối fit. Lưu danh sách sample ID đã dùng. Sampling giúp giảm lặp nhưng không biến frame cùng video thành mẫu độc lập. Không ép temporal neighbors theo frame kế tiếp trong danh sách train đã subsample.

## 6. Mốc C — Một quy trình ảnh và mask chung

Giữ canonical canvas và shape thực tế Phase 1 cho CV. `liquid_roi` có thể là toàn canvas đã mask; xác minh thực tế thay vì giả định nó là tight crop.

Với PaDiM, baseline giữ tỷ lệ ảnh: nếu input là H=512, W=256 thì dùng `img_size=(512,256)` theo thứ tự H,W của torchvision. Cho phép lựa chọn nhỏ hơn `(256,128)` để đo trade-off. Không tự ép thành 224 × 224. Báo input shape, feature grid, d_dim và tài nguyên thực dùng.

Quy định ngoài mask: fill bằng màu cố định được lưu/config hoặc reference chỉ học từ train; cùng quy tắc fit/infer. Không để mặt nạ động tạo mép tương phản khác nhau tùy split. Fit stats PaDiM phải tính validity ở patch và sample; patch ít mẫu hợp lệ bị đánh dấu unsupported. Một baseline conservative có thể dùng support mask ổn định từ train, nhưng phải báo tỷ lệ coverage bị mất. Không dùng thông tin mask test để học support.

Downsample valid mask sang feature grid bằng area coverage; chỉ dùng patch đạt coverage quy định. Vẫn kiểm tra khả năng contamination do receptive field gần biên. Sau upsample, score pooling chỉ trên pixel hợp lệ và supported. Có thêm ảnh/map raw để nhìn lỗi bị che bởi mask.

Weight mask là lựa chọn ablation. Baseline hard-mask là chính; giảm trọng số sát thành có thể làm mất dị vật thật nên cần đo coverage và khả năng bỏ sót vùng biên.

## 7. Mốc D — CV-only baseline

### D1. Fit normal reference

Theo pixel, chỉ dùng sample train có pixel valid. Tính median grayscale `B`, median absolute deviation `MAD`, count và support mask. Dùng `sigma_robust = 1.4826 * MAD`; thêm floor cấu hình để vùng MAD=0 không sinh score vô hạn. Lưu reference, count, support, config và fingerprint.

### D2. Tín hiệu độc lập

- Intensity residual: `abs(I-B) / max(sigma_robust, noise_floor)`.
- Gradient residual: tính Sobel dx và dy riêng rồi gradient magnitude; so với reference gradient học từ train. Không dùng riêng Sobel(1,1) làm gradient magnitude.
- DoG residual: so DoG hiện tại với phân phối normal DoG, không threshold raw DoG vì thành chai normal cũng có edge.
- Temporal residual: sai khác ROI với frame trước hợp lệ, dùng giao mask và cùng video/bottle ID. Reset khi frame lỗi, ID đổi hoặc timestamp gap quá lớn. Ghi delta-time; giới hạn khoảng cách thời gian hoặc dùng interval cố định, không coi score ở mọi FPS/tốc độ là tương đương.

Chạy intensity baseline trước, thêm từng cue làm ablation. Nếu kết hợp cues, scale theo train stats và khóa trọng số từ trước hoặc development set; lưu công thức/config. Không min-max riêng từng frame vì normal yếu cũng bị tô đỏ mạnh.

## 8. Mốc E — PaDiM-only baseline

Tái sử dụng `kien/src/padim.py` sau khi kiểm tra, hoặc tạo wrapper Phase 2; giữ pipeline cũ chạy được.

Yêu cầu triển khai:

- BGR→RGB đúng, ImageNet normalization, backbone eval và no-grad.
- Seed chọn chiều cố định, `d_dim` cấu hình được; bắt đầu 100, giảm nếu train/support quá ít và ghi lý do.
- Covariance dùng các sample hợp lệ theo patch. Regularization epsilon cấu hình được; ghi count/rank/unsupported, kiểm tra NaN/Inf.
- Batch/chunk features và covariance để không giữ quá nhiều tensors/RAM; in ước lượng bộ nhớ trước fit ở độ phân giải cao.
- Lưu input size, backbone weights identifier, selected indices, mean/covariance representation, support mask, config/split/preprocessing hashes và schema version.
- Load phải phát hiện mismatch; không âm thầm reuse cache cũ.
- Trả heatmap raw theo canonical coordinates. Thử sigma=0 baseline và sigma nhỏ được khóa; sigma=4 không mặc định là tốt cho sợi/hạt nhỏ.
- Smoke fit→save→load→predict phải cho score/map tương đương trong tolerance được ghi.

Không gọi anomaly map là xác suất. Đầu ra raw anomaly score chưa phải confidence hiệu chuẩn.

## 9. Mốc F — Pooling và calibration

Tách threshold frame decision và threshold pixel/candidate localization. Không dùng một số duy nhất cho cả hai chỉ vì API cũ có `threshold`.

Pooling cần xuất: max, mean top 1% và mean top-k (k/config explicit). Chỉ lấy vùng hợp lệ; N=0 trả `uninspectable`, không trả normal. Mean top 1% có thể làm loãng vật thể rất nhỏ; chỉ gọi là phương án thử nghiệm, không mặc định tốt hơn max.

Chọn trước primary pooling (đề xuất max làm baseline), báo các lựa chọn khác là ablation. Nếu lựa chọn theo anomaly development, giữ test kín.

Calibration normal:

1. Fit reference/model từ train.
2. Tính scores normal calibration.
3. Ngưỡng frame theo quantile mục tiêu cấu hình, khởi đầu 0.99; báo số frame/video, empirical exceedance và tính tương quan.
4. Tính score theo lượt chai, mặc định max frame score trong cửa sổ quan sát cố định. Calibrate threshold lượt chai riêng từ normal calibration.
5. Bốn normal calibration video không đủ chứng minh false reject 1%; lưu cảnh báo hạn chế số group trong report. Quantile nội suy không tạo thêm bằng chứng thống kê.
6. Khóa thresholds/config rồi chạy test một lần cho báo cáo chính.

Pixel threshold có thể dùng phân phối normal calibration valid pixels với sampling cân bằng theo video, nhưng pixel tail không đồng nghĩa bottle false reject rate. Report tỷ lệ blob giả trên normal riêng.

Score per-bottle ở Phase 2 là baseline chưa tracking: cửa sổ hợp lệ và số frame ảnh hưởng max. Báo duration/frame count; dùng cùng quy tắc cửa sổ mọi phương pháp. Không dùng tiêu chí thời gian quá dài làm biến mất chai nhanh.

## 10. Mốc G — Candidate localization và đánh giá

Threshold map, connected components, xuất bbox canonical xyxy, area, score, frame/sample ID và mask coverage. Baseline không morphology opening 5×5. Nếu lọc diện tích/chiều dài phải có ablation vì sợi mảnh dễ bị xóa.

Không nói đã định vị đúng từ heatmap đẹp. Nếu chưa có bbox/mask ground truth: chỉ tính metrics mức lượt chai/video với nhãn confirmed, xuất overlay để review và ghi localization chưa đo được.

Nếu có annotations canonical: tính precision/recall matching với IoU được khai báo; nếu mask: thêm pixel AUROC/AUPR và region metric khi có evaluator đúng. Không đưa pixel metrics cho dữ liệu chỉ có video label. Bbox về frame gốc cần full inverse rotation/crop/resize; phép scale theo axis-aligned bbox của pipeline cũ không đúng sau affine.

Report chính gồm:

- Lượt chai positive phát hiện / tổng lượt positive confirmed; cần phân biệt event label với frame visibility label.
- Normal false reject: số lượt normal bị báo / số lượt normal inspectable.
- Số lượt uninspectable và tỷ lệ coverage trên toàn bộ video, kể cả video không có frame hợp lệ.
- AUROC/AUPR mức lượt chai nếu đủ cả hai nhãn, kèm n; nếu undefined ghi null và lý do.
- Breakdown category để hiểu dạng khó; không train classification.
- Runtime median/p95, decode/preprocess/model tách riêng, device/input shape và RAM; GPU đo có synchronize, warmup.
- Worst normal hotspots và missed positive overlays.

Không dùng label positive của video cho mọi frame để tính frame recall nếu dị vật không nhìn thấy ở tất cả frame. Đánh giá uncertainty bằng group/video; không bootstrap frame như mẫu độc lập.

## 11. Files Gemini cần tạo

```text
kien/
  configs/phase2_baselines.yaml
  src/phase1/adapter.py
  src/phase2/{__init__,manifest,dataset,cv_reference,padim_adapter,
              scoring,calibration,evaluation,visualization}.py
  scripts/phase2/{__init__,audit,export,split,fit_cv,fit_padim,
                  calibrate,evaluate}.py
  tests/test_phase2_*.py
  notebooks/02_canonical_anomaly_baselines_phase2.ipynb
  output/phase2_baselines/<run_id>/
    dataset/{manifest.jsonl,splits.json,label_roles.json}
    artifacts/{cv_reference.npz,padim_stats.pt,thresholds.json}
    reports/{dataset_audit.json,frame_scores.csv,bottle_scores.csv,
             metrics.json,baseline_comparison.csv,run_summary.md}
    debug/
```

Tên module có thể điều chỉnh theo project conventions sau khi đọc code. Mọi CLI có `--help`, `--config`, `--run-dir`; fit/load/evaluation lấy cùng manifest/splits. Khởi chạy từ `NCKH/kien` bằng `python -m scripts.phase2.<command>`; thêm package marker nếu cần. Notebook chạy được từ kien hoặc project root với resolution rõ ràng.

CLI thứ tự đề xuất, Gemini phải hiện thực các cờ đúng tài liệu cuối:

```text
python -m scripts.phase2.audit --config configs/phase2_baselines.yaml
python -m scripts.phase2.export --config configs/phase2_baselines.yaml
python -m scripts.phase2.split --config configs/phase2_baselines.yaml
python -m scripts.phase2.fit_cv --config configs/phase2_baselines.yaml
python -m scripts.phase2.fit_padim --config configs/phase2_baselines.yaml
python -m scripts.phase2.calibrate --config configs/phase2_baselines.yaml
python -m scripts.phase2.evaluate --config configs/phase2_baselines.yaml
```

Run ID phải cấu hình/ghi trong run metadata để các command nối cùng run, không mỗi command tự tạo thư mục khác. Output atomic khi có thể; `--resume` kiểm tra fingerprint trước dùng lại.

## 12. Kiểm chứng và điều kiện hoàn thành

Tests cần tập trung vào lỗi thực tế: split/group disjoint; thiếu mask; path Unicode; empty valid region; invalid outside-mask không đổi pooling; reset temporal cue khi ID/gap đổi; adapter shape/orientation; PaDiM reload/config mismatch; thresholds chỉ dùng calibration.

Chạy theo thứ tự:

1. Audit toàn bộ metadata/artifacts, role mapping và splits.
2. Smoke preprocessing/export đoạn ngắn normal + positive; đối chiếu Phase 1.
3. Smoke CV và PaDiM với subset, finite scores và fit/save/load.
4. Normal calibration và kiểm tra hotspots.
5. Test khóa cấu hình và xuất comparison/debug/reports.

Hoàn thành khi có manifest được kiểm tra, splits không leak, model/reference tái nạp được, thresholds có provenance, cả hai baseline dùng cùng samples/masks, bảng metrics honest theo đơn vị nhãn có sẵn, coverage/uninspectable được báo và hướng dẫn chạy lại.

Nếu thiếu nhãn xác nhận, dữ liệu test độc lập, pretrained weights hoặc tài nguyên chạy đủ: hoàn tất phần code/tests/export có thể chạy, ghi chính xác phần chưa chạy và nguyên nhân vào `run_summary.md`. Không ghi hoàn thành thí nghiệm khi mới smoke test.

## 13. Chỉ dẫn cuối cho Gemini

Triển khai lần lượt A→G. Bắt đầu audit và adapter/data contract, sau đó CV intensity baseline, rồi PaDiM, calibration và evaluation. Các trọng số/ngưỡng trong tài liệu là giá trị khởi đầu, phải lưu vào config và báo hạn chế. Đọc code hiện có, tái sử dụng có kiểm chứng, giữ kết quả cũ và cung cấp file runnable cùng báo cáo kiểm thử thực tế. Báo cáo cuối cần nêu files thay đổi, lệnh chạy, checks đã chạy, kết quả đo thực tế và các việc còn thiếu dữ liệu/nhãn.
