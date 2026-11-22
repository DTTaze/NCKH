# Kế hoạch bổ sung PatchCore, EfficientAD và Reverse Distillation

**Trạng thái:** chỉ là kế hoạch để duyệt; chưa triển khai notebook, script, model hoặc chạy thí nghiệm.  
**Phạm vi:** `NCKH/kien/`; đường dẫn trong tài liệu tính từ thư mục này.

## 1. Mục tiêu và trạng thái hiện tại

- Tạo ba notebook riêng: `notebooks/05_patchcore_frame_benchmark.ipynb`, `notebooks/06_efficientad_frame_benchmark.ipynb`, `notebooks/07_reverse_distillation_frame_benchmark.ipynb`.
- Đưa kết quả của **PaDiM + ba mô hình mới** vào bảng so sánh chính của `notebooks/04_frame_level_model_comparison.ipynb`. Giữ CV Reference, CV Gradient và CV DoG trong bảng baseline phụ để không mất kết quả đang có. Như vậy notebook 04 có bốn mô hình anomaly chính và ba baseline CV, không nhầm “bốn mô hình” với bốn dòng hiện tại.
- Tất cả mô hình dùng cùng frame test, nhãn, ROI, cách gộp điểm và định nghĩa metric. Một notebook mô hình có thể chạy độc lập để fit, hiệu chỉnh, chấm điểm và xem lỗi; notebook 04 chỉ tổng hợp/so sánh artifact đã tạo.
- Hiện `phase3_frame_benchmark.py` ghi một `frame_scores.csv` chứa PaDiM và ba baseline CV. `frame_model_comparison.py` nhập danh sách `MODELS` cố định từ đó và buộc cả bốn dòng có cùng frame. Cần tách phép so sánh khỏi danh sách cứng và đọc thêm artifact của ba notebook mới; không sửa trực tiếp CSV kết quả cũ.
- Run hiện tại `phase2_run_02` có 439 ROI train normal, 425 frame hiệu chỉnh normal từ 4 video và 3.107 frame test đã chấm. Những con số này là mốc đối chiếu, không phải yêu cầu cứng cho run sau. Test này đã được xem để phân tích lỗi; mọi thử nghiệm mô hình mới trên chính test đó là **pilot/exploratory**. Kết quả công bố cuối cần video/session holdout mới, chưa được dùng để chọn mô hình hoặc ngưỡng.

## 2. Kiến trúc file dự kiến

```text
kien/
├─ notebooks/
│  ├─ 04_frame_level_model_comparison.ipynb
│  ├─ 05_patchcore_frame_benchmark.ipynb
│  ├─ 06_efficientad_frame_benchmark.ipynb
│  └─ 07_reverse_distillation_frame_benchmark.ipynb
├─ configs/
│  └─ frame_anomaly_models.yaml             # tham số riêng + giao thức chung
├─ src/
│  ├─ benchmark/                            # dùng chung, không thuộc model nào
│  │  ├─ data.py                             # manifest, annotation, ROI/mask, frame key
│  │  ├─ protocol.py                         # split, fingerprint, kiểm tra coverage
│  │  ├─ scoring.py                          # map → frame score → prediction
│  │  ├─ calibration.py                      # hiệu chỉnh ngưỡng
│  │  ├─ metrics.py                          # metric và bootstrap theo video
│  │  └─ comparison.py                       # ghép và kiểm tra artifact các model
│  └─ models/
│     ├─ padim/adapter.py                    # cầu nối đến PaDiM Phase 2 hiện có
│     ├─ patchcore/{adapter,fit}.py
│     ├─ efficientad/{adapter,fit}.py
│     └─ reverse_distillation/{adapter,fit}.py
├─ scripts/models/
│  ├─ padim/export_existing.py               # xuất/kiểm tra artifact PaDiM hiện có
│  ├─ patchcore/{fit,calibrate,score}.py
│  ├─ efficientad/{fit,calibrate,score}.py
│  └─ reverse_distillation/{fit,calibrate,score}.py
└─ output/model_benchmark/<study_id>/
   ├─ patchcore/<model_run_id>/...
   ├─ efficientad/<model_run_id>/...
   ├─ reverse_distillation/<model_run_id>/...
   └─ comparison/...
```

Tên file trong sơ đồ là đầu ra dự kiến, chưa tồn tại. Mỗi mô hình có folder script và module riêng; tiền xử lý, giao thức và metric nằm ở `src/benchmark/` để không nhân bản logic. PaDiM hiện ở `src/phase2/padim_adapter.py` và `scripts/phase2/fit_padim.py`: giữ nguyên checkpoint/CLI cũ, dùng adapter mỏng để đưa kết quả vào hợp đồng mới, tránh tạo hai cách fit PaDiM khác nhau. Các hàm đang đúng trong `phase3_frame_benchmark.py` và `frame_model_comparison.py` sẽ được tái sử dụng hoặc chuyển dần; giữ API cũ cho notebook 03 và output Phase 3.

## 3. Giao thức dữ liệu và chống rò rỉ

1. **Nguồn duy nhất:** đọc cùng `output/phase2_baselines/<run_id>/dataset/manifest.jsonl`, `splits.json`, `run_metadata.json`, video gốc và JSON trong `annotations/`. Khóa frame bằng `(video đường dẫn tương đối chuẩn hóa, frame_idx)`; kiểm tra `timestamp_ms`, nhãn, category và split giống nhau giữa mọi mô hình. Không ghép bằng tên file đơn lẻ.
2. **Train:** chỉ `train_normal` đã xác nhận, cùng tập sample ID dùng cho PaDiM nếu đối chiếu run cũ. Dùng ảnh ROI/mask chuẩn từ Phase 2; không huấn luyện bằng frame test hoặc nhãn của video bất thường. Nếu mô hình yêu cầu thống kê nội bộ, tính từ train normal hoặc một phần train normal tách theo video và lưu rõ sample ID; không dùng test.
3. **Input:** ROI chuẩn 512×256 theo `phase2_run_02`, giữ tỷ lệ chai và quy tắc tô ngoài mask. Chuyển BGR→RGB và chuẩn hóa theo yêu cầu từng backbone; lưu transform chính xác. Nếu thư viện không nhận 512×256, dùng padding giữ tỷ lệ, bỏ padding khỏi bản đồ điểm trước khi chấm; không kéo méo ảnh mà không ghi nhận. Mọi map trả về tọa độ canonical 512×256, cùng valid/liquid inspection mask trước pooling.
4. **Validation:** dùng `val_calibration` normal để đặt ngưỡng cho mỗi mô hình theo cùng `frame_quantile=0.99` và `primary_pooling=max` của giao thức hiện tại. PaDiM giữ ngưỡng đã khóa của run cũ khi làm bảng pilot, không hiệu chỉnh lại bằng test. Tránh dùng ngưỡng/normalization hậu xử lý do thư viện tự ước lượng từ test; ghi riêng các bước normalization nội bộ, nếu có. Bốn video normal validation là ít: phải nêu độ bất định, không diễn giải quantile 0,99 như tỷ lệ báo nhầm 1% chắc chắn ngoài thực tế.
5. **Test:** chỉ `test_normal` và `test_anomaly` có nhãn frame từ annotation, `split_match_method=full_path`, tiền xử lý khớp Phase 2. Không lấy nhãn video áp cho toàn bộ frame. Frame lỗi giải mã, thiếu ROI hoặc map không hợp lệ phải được ghi vào coverage/failure; so sánh ghép cặp chỉ chạy nếu mọi mô hình có đủ cùng frame đủ điều kiện. Không âm thầm bỏ frame khó.
6. **Holdout cho bài báo:** nếu chọn mô hình, cỡ ảnh, pooling hoặc ngưỡng sau khi xem test hiện tại, đánh dấu toàn bộ bảng hiện tại `pilot`. Thu thập/chốt nhãn và chia video/session holdout mới; khóa phương án trước khi chạy holdout. Nếu có session/chai vật lý chung qua nhiều video, split theo nhóm đó thay vì chỉ theo video. Khi cần chọn ngưỡng tối ưu cho recall, tạo validation có cả dương lẫn âm theo nhóm và hiệu chỉnh lại **cả bốn** mô hình theo một chính sách đã chốt.

## 4. Hợp đồng đầu ra chung cho mỗi mô hình

Mỗi notebook tạo artifact trong folder model của `study_id`; không ghi đè `output/phase3_frame_benchmark/phase2_run_02/`.

| Artifact | Nội dung bắt buộc |
| --- | --- |
| `checkpoint/` | Trọng số hoặc memory bank, cấu hình model, backbone/nguồn pretrained, transform, seed, phiên bản thư viện; hash của manifest/split/train samples/preprocessing. |
| `calibration.json` | Ngưỡng frame, `source_split=val_calibration`, pooling, quantile, số frame và video/group normal, hash checkpoint và dữ liệu dùng để hiệu chỉnh. |
| `test_frame_scores.csv` | Mỗi `(model, video, frame_idx)` đúng một dòng; `timestamp_ms`, `category`, `label`, `split`, `score`, `threshold`, `pred`, `score_max`, `score_top_pct`, `score_top_k`, `inspectable_pixels`, `mask_coverage`, `latency_ms`, `split_match_method`, `preprocess_matches_phase2`, `annotation_file`. `score` là điểm dị thường liên tục, **không phải xác suất**. |
| `coverage_by_video.csv` và `failed_frames.csv` | Số frame được chọn/đã chấm/lỗi theo video và lý do lỗi; bao gồm video được chọn nhưng 0 frame chấm thành công. |
| `protocol.json` | `study_id`, `model_run_id`, `phase2_run_id`, code revision, hash dữ liệu/annotation/config/checkpoint, thiết bị, dtype, kích thước đầu vào, mask/pooling, thời gian chạy, trạng thái `pilot` hoặc `untouched_holdout`. |

Module chung kiểm tra schema, kiểu dữ liệu, điểm hữu hạn, `pred == (score >= threshold)`, không trùng key, hash và provenance trước khi ghép. Giữ output riêng của PaDiM hiện tại; bước `export_existing.py` đọc và xác minh các dòng PaDiM trong Phase 3 rồi tạo manifest tham chiếu, không tạo score mới hay sửa file nguồn. Nếu không chứng minh được PaDiM và ba model mới dùng cùng dữ liệu/tiền xử lý, notebook 04 dừng thay vì in bảng chính.

## 5. Công việc riêng của từng mô hình và notebook

| Notebook | Fit và điểm dị thường | Kiểm tra riêng |
| --- | --- | --- |
| **05 PatchCore** | Trích đặc trưng patch từ ROI normal, tạo memory bank/coreset; khoảng cách nearest neighbor tạo anomaly map. Lưu backbone, layer, seed, tỷ lệ coreset và kích thước memory bank. | Thử batch nhỏ và dự toán VRAM/RAM; xác nhận map căn đúng chai, đặc biệt dị vật nhỏ. |
| **06 EfficientAD** | Huấn luyện teacher–student và thành phần autoencoder theo triển khai đã khóa; lưu teacher weights, nguồn pretraining/auxiliary data nếu có, số bước/seed và map normalization. | Tách rõ thống kê nội bộ của model khỏi ngưỡng quyết định chung; không dùng test cho quantile chuẩn hóa. Đo thời gian sau warmup, GPU synchronize khi đo CUDA. |
| **07 Reverse Distillation** | Huấn luyện decoder trên train normal với encoder pretrained; sai khác đặc trưng đa tỉ lệ tạo anomaly map. Lưu backbone/layers, số epoch, optimizer, seed và checkpoint tốt nhất theo quy tắc **không nhìn test**. | Kiểm tra overfit với số video normal ít, kích thước map và hotspot ở vùng biên chai. |

Mỗi notebook có các phần giống nhau: chọn `study_id`/`run_id` và thiết bị; kiểm tra manifest và provenance; cấu hình model; fit hoặc load checkpoint; hiệu chỉnh ngưỡng; score **toàn bộ** frame test; bảng coverage/metric tạm; gallery TP/FP/FN/TN và heatmap; in đường dẫn artifact. Chế độ chỉ đọc artifact mặc định khi đã chạy xong, chế độ chạy lại rõ ràng. Không đặt logic train/metric dài trong cell: notebook gọi module/script riêng để có thể kiểm thử và chạy lại bằng CLI.

Nguồn triển khai dự kiến là một phiên bản **Anomalib được khóa** nếu chạy tương thích với Python/PyTorch/CUDA hiện có và cho phép lấy raw anomaly map trước postprocessing; cả ba model đều có trong [tài liệu model ảnh của Anomalib](https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/). Trước khi chốt dependency, làm smoke test trên Windows với ROI 512×256, kiểm tra giấy phép/trọng số pretrained và khóa phiên bản/commit. Nếu một model cần triển khai riêng, vẫn phải tuân thủ hợp đồng dữ liệu và đầu ra trên. Phương pháp tham chiếu: [PatchCore](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html), [EfficientAD](https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html), [Reverse Distillation](https://openaccess.thecvf.com/content/CVPR2022/html/Deng_Anomaly_Detection_via_Reverse_Distillation_From_One-Class_Embedding_CVPR_2022_paper.html).

## 6. Notebook 04 và metric thống nhất

- Bổ sung danh sách **bốn mô hình anomaly chính**: `PaDiM`, `PatchCore`, `EfficientAD`, `Reverse_Distillation`; không lấy danh sách cố định từ `phase3_frame_benchmark.MODELS`. CV Reference/Gradient/DoG nằm ở bảng phụ và có thể vẽ cùng đồ thị nếu được bật.
- Đọc các CSV riêng, đối chiếu một tập frame **giống hệt** và nhãn giống hệt; so hash input, split, ROI/preprocess, chính sách mask/pooling và ngưỡng. Nếu thiếu artifact, notebook chỉ rõ model/file cần chạy, không tự bỏ model khỏi bảng bốn mô hình.
- Dùng duy nhất `src/benchmark/metrics.py` cho cả notebook 05–07 và notebook 04. Bảng chính theo frame gồm `n_videos`, `n_frames`, dương/âm, TP/FP/FN/TN, recall, specificity, precision, F1, balanced accuracy, AUROC và AUPRC (average precision). Metric không xác định khi một lớp vắng mặt được ghi `NaN` kèm lý do; không ép thành 0.
- Báo cáo **recall tại mức báo nhầm đã khóa** và số FP trên 1.000 frame normal để hiểu lỗi bỏ sót; thêm bảng theo loại dị vật và video. Không xếp hạng dựa vào accuracy đơn lẻ vì tỷ lệ dương/âm có thể lệch. Đường ROC/PR dùng score liên tục; ngưỡng trên test chỉ để mô tả, không chọn ngưỡng mới từ đường cong test.
- Khoảng tin cậy 95% và chênh lệch với PaDiM dùng **paired bootstrap theo video/group**: cùng video được lấy mẫu cho mọi model, không coi các frame liên tiếp là độc lập. Nêu số video độc lập và số bootstrap hợp lệ. Nếu nhóm session có sẵn, dùng session làm đơn vị bootstrap.
- Hiển thị bảng cấu hình/provenance song song với kết quả: backbone, input shape, train samples, pretrained data, threshold source, thiết bị và thời gian. Gallery FN/FP cho từng model dùng chung frame key để xem mô hình nào bắt được frame PaDiM bỏ sót; nhiệt đồ chỉ là minh họa, không báo localization metric nếu chưa có mask/bbox ground truth.
- Tên và chú thích bảng ghi rõ `pilot` cho test hiện tại. So sánh cuối cùng trên holdout mới là một `study_id` riêng; không ghi đè hoặc trộn hai nghiên cứu.

## 7. Thứ tự triển khai và điều kiện nghiệm thu

1. **Khóa giao thức:** xác nhận danh sách frame/split, nhãn, hash và bộ test pilot; viết schema artifact chung, module đọc ROI/map và kiểm tra frame key. Chạy thử PaDiM qua adapter để chứng minh score/threshold khớp tuyệt đối với output hiện tại.
2. **Môi trường:** smoke test dependency, pretrained weights, CPU/GPU trên Windows; ghi phiên bản thực tế vào file môi trường riêng cho benchmark. Không áp dụng `KMP_DUPLICATE_LIB_OK=TRUE` làm cách sửa OpenMP mặc định; nếu import lỗi phải xác định xung đột thư viện.
3. **Model theo thứ tự:** PatchCore → EfficientAD → Reverse Distillation. Với từng model: smoke fit/load/infer, kiểm tra finite map và mask, fit toàn train normal, calibration trên normal val, score toàn test, lưu checkpoint/coverage/metadata, chạy notebook sạch. Không chuyển sang bảng chính khi còn frame test lỗi.
4. **Tổng hợp:** cập nhật notebook 04 và `frame_model_comparison.py`/module chung để đọc bốn artifact, tính lại metric/CI ghép cặp; giữ bảng CV phụ và notebook 03 chạy được. Cập nhật README và hướng dẫn lệnh chạy sau khi code hoàn tất.
5. **Kiểm thử bắt buộc:** test rò rỉ split/group; hash hoặc transform khác phải dừng; thiếu/nhân đôi frame phải dừng; cùng map/pooling cho cùng score; save→load→predict; ngưỡng không dùng test; metric từ ma trận nhầm lẫn; bootstrap dùng video nguyên vẹn; Unicode Windows path; notebook chạy từ `kien/` và `notebooks/`.

**Hoàn thành phần code** khi ba notebook chạy end-to-end, bốn mô hình cùng 3.107 frame pilot (hoặc giải thích minh bạch nếu bộ dữ liệu đã đổi), output có provenance/coverage, notebook 04 tính cùng metric trên đúng các frame và kiểm thử đạt. **Hoàn thành đánh giá khoa học cuối** chỉ khi đã có holdout mới chưa dùng để phát triển và báo cáo riêng theo giao thức đã khóa. Kế hoạch này không yêu cầu tạo holdout hoặc chạy model ngay ở giai đoạn duyệt.
