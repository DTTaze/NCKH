# Phase 2 — Kế hoạch hoàn thiện và kiểm chứng

Tài liệu này bổ sung cho [IMPLEMENTATION_PLAN_PHASE_2.md](IMPLEMENTATION_PLAN_PHASE_2.md). Giữ nguyên các yêu cầu A–G trong plan gốc; dùng tài liệu này để sửa những khoảng trống đã thấy trong `phase2_run_01` và chốt điều kiện nghiệm thu. Đường dẫn bên dưới tính từ `NCKH/kien/`.

## 0. Trạng thái xuất phát và nguyên tắc báo cáo

- Đã có module/CLI Phase 2, manifest 6.934 frame thuộc 52 video, split theo video không giao nhau, hai baseline và báo cáo `phase2_run_01`. Bộ test hiện có chạy 15/15 pass trong môi trường kiểm tra.
- Kết quả hiện tại là **pilot**. Bảng PaDiM 21/21 lượt positive và 0/4 lượt normal báo sai chỉ mô tả split đã chạy; chưa chứng minh khả năng tổng quát. Bốn video normal test quá ít để kết luận false reject rate thực tế thấp.
- Không ghi đè `phase2_run_01`. Dùng `run_id` mới cho lần sửa/đánh giá. Lưu code version, config và mọi artifact theo run mới.
- Test cũ đã được xem. Nếu thay mô hình, pooling, mask, threshold hay quy tắc chọn mẫu dựa trên kết quả test cũ, coi test cũ là exploratory. Cần một holdout độc lập mới để báo cáo chính; nếu chưa có, ghi rõ `pilot, no untouched test set` và không quảng bá chỉ số như đánh giá cuối.
- Mọi nhãn `confirmed` phải có nguồn xác nhận theo **video hoặc lượt chai**. Tên thư mục và cờ `normal=false` của Phase 1 không tự tạo ground truth. Nếu chưa có xác nhận, chuyển sang `pending`; không đưa vào fit/calibration/metrics có nhãn.

## 1. P0 — Khóa dữ liệu, nhãn và provenance trước khi sửa mô hình

### 1.1 Audit đầy đủ và đối soát metadata

**Sửa:** `scripts/phase2/audit.py`, `scripts/phase2/split.py`, `src/phase2/manifest.py`, `src/phase1/adapter.py` nếu cần.

1. Xuất audit theo từng video: `video_id`, relative path, category, số frame nguồn, frame accepted, số ROI/valid mask/weight thực có, shape/dtype, timestamp/FPS, config hash, số frame bị loại và lý do. Giữ cả video có 0 ROI.
2. Ghép metadata với ảnh bằng `(video_id, bottle_id, frame_idx)`. Không dùng `stem` làm khóa duy nhất. Phát hiện stem trùng giữa category/thư mục, ID trùng, timestamp thiếu/không tăng, metadata thiếu hoặc không khớp `quality_ok`.
3. Kiểm tra **toàn bộ** record trước khi ghi manifest chính thức: ảnh BGR `uint8`, mask nhị phân cùng H×W, weight `float32` hữu hạn trong `[0,1]`, weight ngoài valid mask bằng 0; tất cả path tồn tại. Ghi `dataset_rejections.jsonl` với sample ID và nguyên nhân rồi dừng, hoặc loại record có giải thích và báo số lượng. Không báo “validated” sau khi chỉ kiểm tra 100 record đầu.
4. Review ảnh đại diện nhiều video normal/positive, nhiều vị trí và pose; ghi danh sách mẫu, kết luận alignment và trường hợp lỗi. Đánh dấu rõ preprocessing hiện mới được thử với nước có màu, chưa chứng minh cho nước trong.

**Nhãn:** tạo `dataset/label_roles.json` hoặc bảng CSV theo **video_id** (và bottle ID nếu một video có nhiều lượt), gồm `label`, `label_status`, `verified_by`, `verified_at`, `evidence_or_note`. `thành chai` phân biệt positive/hard negative/unknown; không ép cả category vào một nhãn. Nếu không thể xác minh người thu thập, để `pending`.

**Đạt khi:** audit bao phủ cả 52 video nguồn hoặc giải thích thay đổi tập nguồn; mọi manifest record có metadata/artifact khớp; không có `confirmed` chỉ do suy từ tên category.

### 1.2 Split và fingerprint không rò rỉ

**Sửa:** `src/phase2/manifest.py`, `scripts/phase2/split.py`, phần load của CV/PaDiM/calibration/evaluation.

1. Dùng `group_id` theo session/chai vật lý nếu có bằng chứng; nếu chưa có, dùng video ID và ghi giới hạn đó trong report. Kiểm tra group chỉ thuộc một split, không chỉ kiểm tra video ID.
2. Lưu danh sách video/group và sample ID theo split trước fit; normal train lấy mẫu tối đa 40 frame/video, cách ít nhất 100 ms; calibration/test giữ toàn bộ frame hợp lệ. Lưu seed và danh sách mẫu fit chính xác.
3. Tạo `run_metadata.json` gồm schema version, dataset root, code revision, full config hash, preprocessing hash, manifest hash, splits hash, label-role hash, train-sample hash, pretrained weight identifier và thời điểm tạo. Artifact CV/PaDiM/thresholds lưu các hash liên quan và input shape.
4. Mọi lệnh fit/calibrate/evaluate kiểm tra hash/schema/shape và vai trò dữ liệu trước khi load. Mismatch phải dừng với thông báo cụ thể; `--resume` chỉ dùng artifact khi fingerprint khớp. Viết artifact qua file tạm rồi đổi tên khi hoàn chỉnh.

**Đạt khi:** thử sửa config, split, manifest hoặc checkpoint bất kỳ đều bị phát hiện; train chỉ gồm confirmed normal train, calibration chỉ gồm confirmed normal calibration.

## 2. P1 — Làm baseline đúng với phép đo được công bố

### 2.1 CV: intensity là baseline chính; cue khác là ablation

**Sửa:** `src/phase2/cv_reference.py`, `scripts/phase2/calibrate.py`, `scripts/phase2/evaluate.py`, config.

- Chốt `CV_intensity` làm baseline chính nếu tiếp tục dùng `cue_weights` mặc định. Notebook và báo cáo phải ghi đúng như vậy. Nếu muốn báo CV kết hợp, truyền trọng số từ config cho **cả calibration và test**, lưu công thức/trọng số trong artifact và chạy ablation intensity, +gradient, +DoG, +temporal riêng.
- Gradient dùng Sobel dx/dy và magnitude; DoG đối chiếu phân phối normal train. Scale của từng cue chỉ từ train. Temporal chỉ so cùng `(video_id, bottle_id)`, mask giao nhau và `dt` hợp lệ; reset khi frame lỗi, ID đổi hoặc gap lớn, ghi `dt_ms`/tỷ lệ frame có temporal cue. Không coi frame được subsample để fit là temporal neighbor.
- Với bất kỳ thay đổi cue/trọng số nào sau khi đã xem test cũ, áp dụng nguyên tắc holdout ở mục 0.

**Đạt khi:** tên model, config, threshold và score report cùng mô tả đúng cue thực chạy; có bảng ablation hoặc ghi rõ chỉ có intensity baseline.

### 2.2 PaDiM: mask, tài nguyên và checkpoint

**Sửa:** `src/phase2/padim_adapter.py`, `scripts/phase2/fit_padim.py`, config.

- Chốt quy tắc pixel ngoài valid mask (màu fill cố định hoặc reference học **chỉ từ normal train**) và áp dụng giống nhau khi fit/infer. Đo coverage patch/pixel bị loại; kiểm tra hotspot gần biên do receptive field. Giữ raw map để review bên cạnh map đã mask.
- Giữ tỷ lệ H:W của canonical input; báo shape ảnh, feature grid, `d_dim`, patch count/support count/rank, số patch unsupported và NaN/Inf. In ước lượng RAM trước fit; tránh giữ toàn bộ feature tensor của mọi frame nếu vượt ngân sách, dùng batch/chunk và thống kê theo patch.
- Checkpoint lưu weight identifier, selected channel indices, fill rule, patch thresholds, Gaussian sigma, hashes và schema. Khi load, dựng lại transform đúng `img_size` lưu trong checkpoint rồi so khớp config mong đợi; không chỉ so schema. Smoke fit→save→load→predict kiểm tra score/map trong tolerance được ghi.
- Báo sigma=0 là baseline hiện tại; sigma khác là ablation phải khóa trước test. Không gọi anomaly score là xác suất/confidence.

**Đạt khi:** checkpoint mismatch thất bại rõ ràng; smoke reload đạt; report có RAM/device/shape/support coverage và ví dụ raw/masked map.

## 3. P2 — Calibration, localization và đánh giá đầy đủ

### 3.1 Calibration độc lập với test

**Sửa:** `src/phase2/calibration.py`, `scripts/phase2/calibrate.py`.

- Lưu riêng frame, bottle và pixel threshold; mỗi threshold ghi pooling, quantile, số frame, số video/group, empirical exceedance, model/split/config hashes. Pixel samples cân bằng theo video với RNG seed cố định. Phân biệt pixel tail với false reject mức chai.
- Lượt chai dùng cùng cửa sổ quan sát cho CV/PaDiM; ghi frame count, start/end timestamp và duration. Nếu cửa sổ không đủ hoặc không có pixel inspectable, ghi `uninspectable` thay vì normal.
- Cảnh báo rõ 4 normal calibration video không chứng minh mức false reject 1% trên quần thể. Không thay pooling/ngưỡng sau khi xem test để giữ nhãn “held-out”.

**Đạt khi:** chạy lại calibration cùng run cho thresholds giống nhau trong tolerance; provenance chỉ trỏ normal calibration; test không xuất hiện trong bất kỳ input calibration nào.

### 3.2 Candidate output và coverage

**Sửa:** `src/phase2/scoring.py`, `scripts/phase2/evaluate.py`, `src/phase2/evaluation.py`, `src/phase2/visualization.py`.

- Xuất `reports/candidates.jsonl` cho **mọi frame inspectable** và mỗi baseline: sample/video/bottle/frame ID, bbox canonical `xyxy`, area, peak/mean score, threshold, mask coverage. Nếu lọc `min_area=15` hoặc chiều dài, báo ablation `min_area=1` để thấy khả năng mất sợi mảnh; mặc định không morphology opening.
- Xuất score max, top 1%, top-k cho từng frame như ablation; `max` là primary pooling đã khóa. Ghi số pixel inspectable và coverage của valid/support mask. Lưu ảnh raw heatmap và overlay của worst normal, missed positive và vài pending case; không kết luận localization đúng nếu chưa có bbox/mask ground truth.
- Tính coverage/uninspectable trên **toàn bộ video audit**, kể cả video 0 ROI; không chỉ trên manifest. Đối với mỗi lượt chai, ghi số frame tổng/accepted/inspectable, duration và nguyên nhân bỏ sót. Nếu video không có bottle ID hợp lệ, báo ở đơn vị video riêng.
- Metrics chính chỉ dùng nhãn confirmed và đơn vị lượt chai/video tương ứng: detected positive/positive inspectable, false rejects/normal inspectable, AUROC/AUPR kèm `n`; undefined là `null` kèm lý do. `pending` có score/overlay nhưng không vào mẫu số. Không tính frame recall từ event label. Localization metrics chỉ thêm khi có annotation canonical thật.
- Đo runtime decode, preprocess, CV/PaDiM riêng; median/p95, device, input shape, RAM, warmup và GPU synchronize nếu dùng GPU. Không gộp pending vào runtime “labeled test” nếu không ghi rõ.

**Đạt khi:** report có candidates, coverage toàn bộ video và các mẫu lỗi trực quan; không có metric thiếu nhãn hoặc mẫu số bị che.

## 4. P3 — Biến notebook thành tài liệu điều phối có thể chạy lại

**Sửa:** `notebooks/02_canonical_anomaly_baselines_phase2.ipynb`; giữ file hiện tại làm bản tham chiếu nếu cần và không ghi đè output cũ.

1. Cell đầu chọn `config`/`run_id`, resolve đường dẫn rõ ràng khi mở từ `kien` hoặc project root; in `run_metadata` và các fingerprint. Không dùng `KMP_DUPLICATE_LIB_OK` như cách sửa lỗi kernel mặc định; ghi nguyên nhân môi trường nếu cần.
2. Cung cấp cell gọi các CLI/module theo thứ tự A→G, với chế độ chỉ đọc artifact đã có để xem báo cáo. Khi thiếu artifact, hướng dẫn **đúng lệnh với `--config` và `--run-dir` của run hiện tại**; không chỉ in tên script.
3. Cell kiểm tra manifest/split thực tế: số record, số video/group mỗi split, giao nhau, rejection count, nhãn pending và hash. Cell CV ghi intensity-only hay cấu hình cue thực; cell PaDiM ghi support coverage và RAM; cell calibration ghi cả frame/bottle/pixel threshold và giới hạn số group.
4. Hiển thị bảng so sánh với tử số/mẫu số, category breakdown confirmed và pending tách riêng, coverage/uninspectable, các candidate rows và raw/overlay heatmaps. Tránh tải toàn bộ checkpoint chỉ để đọc metadata nếu có metadata JSON nhỏ.
5. Chạy notebook từ đầu đến cuối bằng kernel sạch trên run mới; xóa output lỗi/kernel crash và không để markdown kết luận khẳng định vượt quá report. Lưu trạng thái kiểm chứng notebook, command đã chạy và lý do nếu không chạy full dataset.

**Đạt khi:** `Run All` hoàn tất ở chế độ xem artifact và ở chế độ điều phối theo hướng dẫn; notebook không chứa stale output hoặc câu “hoàn toàn tái lập” khi fingerprint/holdout chưa được xác minh.

## 5. Kiểm thử và trình tự thực hiện

### Tests cần bổ sung

- Stem trùng nhưng `video_id` khác; metadata sai `(video_id, bottle_id, frame_idx)`; video 0 ROI; thiếu ROI/mask/weight; invalid weight ngoài mask; Unicode path.
- Group/session disjoint; `selected_sample_ids` chỉ thuộc confirmed normal train; bất kỳ test record nào truyền vào fit/calibration phải bị từ chối.
- Hash mismatch khi load CV, PaDiM, thresholds; checkpoint PaDiM khác `img_size`/fill rule/selected indices; save→load→predict tolerance.
- Empty valid/support region trả `uninspectable`; pixel ngoài mask không đổi pooling; temporal reset khi video/bottle/gap/frame lỗi; candidate bbox/area đúng và `min_area` ablation không xóa sợi tổng hợp.
- Metrics giữ đúng mẫu số confirmed, tách pending, bao gồm video không có ROI và `null` cho AUROC/AUPR undefined.

### Thứ tự chạy nghiệm thu

1. Tạo run mới; audit toàn bộ nguồn, xác minh nhãn, smoke export một đoạn normal + positive và đối chiếu Phase 1; sau đó export toàn bộ vai trò đã chọn, giải quyết rejection.
2. Split và khóa fingerprint; chạy tests về manifest/group/leak.
3. Fit CV intensity, rồi PaDiM trên cùng train sample IDs/masks; smoke reload và finite scores. Chạy ablation chỉ khi có dữ liệu development phù hợp hoặc giữ nhãn pilot.
4. Calibrate trên confirmed normal validation; kiểm tra hotspot và thresholds provenance; khóa config.
5. Evaluate trên test đủ điều kiện **một lần cho báo cáo chính**, xuất reports/debug/candidates; chạy notebook sạch và so khớp số trong notebook với artifact.

CLI vẫn theo plan gốc: `python -m scripts.phase2.{audit,export,split,fit_cv,fit_padim,calibrate,evaluate} --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/<run_id>`. Mỗi CLI phải có `--help`. Lưu chính xác lệnh thực tế trong `reports/run_summary.md`.

## 6. Điều kiện chốt Phase 2

Chỉ đánh dấu **completed** khi manifest được xác minh toàn bộ, split không leak theo group đã biết, nhãn confirmed có nguồn, hai baseline dùng đúng cùng samples/masks, artifact và thresholds phát hiện mismatch, notebook chạy sạch, reports có candidate/coverage/uninspectable và metrics phù hợp với nhãn thật. Nếu thiếu nhãn, holdout mới, annotation localization hoặc tài nguyên pretrained/compute, vẫn hoàn tất code/tests phần khả thi và ghi từng phần chưa làm cùng nguyên nhân trong `reports/run_summary.md`; trạng thái cuối là **pilot / pending evidence**, không ghi hoàn tất thí nghiệm.
