# Tổng hợp nghiên cứu và thực nghiệm phát hiện dị vật trong chai chất lỏng

**Phạm vi chứng cứ:** repository `kien`, run dữ liệu `phase2_roi14_v2`, study so sánh `pilot_phase2_roi14_v2` (trạng thái nghiên cứu: **pilot**). Tất cả nhãn dataset hiện hành được người phụ trách đề tài xác nhận là **confirmed**. Việc xác nhận này không phải bằng chứng về kiểm định độc lập của chuyên gia. Báo cáo phản ánh artifact hiện có; không chạy lại fitting hoặc inference. Đường dẫn tương đối trong tài liệu lấy `kien/` làm gốc.

**Câu hỏi nghiên cứu:** Trên cùng các frame test đã chú giải và cùng Liquid ROI, mô hình nào đạt cân bằng hợp lý giữa phát hiện dị vật, hạn chế loại nhầm chai bình thường và thời gian suy luận?

## Mục lục

1. [Tổng quan đề tài](#1-tổng-quan-đề-tài-và-mục-tiêu)
2. [Dataset và nhãn](#2-dataset-và-phương-pháp-tổ-chức-dữ-liệu)
3. [Tiền xử lý và ROI](#3-pipeline-tiền-xử-lý-và-liquid-roi)
4. [Các mô hình](#4-các-mô-hình-đã-triển-khai)
5. [Fitting và calibration](#5-training-fitting-và-calibration-theo-mô-hình)
6. [Thiết kế benchmark](#6-thiết-kế-benchmark-và-phương-pháp-đánh-giá)
7. [Kết quả](#7-kết-quả-thực-nghiệm)
8. [So sánh và lựa chọn](#8-so-sánh-phân-tích-và-lựa-chọn-mô-hình)
9. [Kiến trúc hệ thống](#9-kiến-trúc-tổng-thể-và-luồng-xử-lý)
10. [Kiểm tra và giới hạn](#10-kiểm-tra-tính-hợp-lệ-giới-hạn-và-hướng-phát-triển)
11. [Kết luận và thông tin cho AI viết báo cáo](#11-kết-luận-và-thông-tin-cho-ai-viết-báo-cáo)

## 1. Tổng quan đề tài và mục tiêu

Hệ thống phân tích video chai chất lỏng chuyển động trên băng chuyền trước nền sáng. Bài toán vận hành là phân biệt `normal`/`anomaly` ở một frame hoặc một lượt chai; bản đồ điểm dị thường (heatmap) chỉ gợi ý vị trí để người nghiên cứu xem xét. Sự phản xạ trên thành chai, mặt nước, bọt khí, dị vật nhỏ hoặc sát thành, chuyển động và thay đổi ánh sáng làm tín hiệu dị thường yếu hoặc gây báo nhầm. Các nhóm có trong dữ liệu hiện hành là `bình thường`, `nhỏ đỏ`, `PET+nhiều dị vật`, `thành chai`, `vật thể đen`; tên nhóm biểu thị điều kiện/loại video, còn nhãn từng frame do annotation quyết định. Nguồn: `data/`, `annotations_roi14_v2/`, `configs/phase2_baselines.yaml`, notebook 01–04.

Frame-level trả một điểm và quyết định cho `(video, frame_idx)`. Bottle-level lấy cực đại các điểm trong observation window của một chai, rồi so với **ngưỡng bottle riêng**; không thể suy ra trực tiếp metric bottle từ confusion matrix frame. Heatmap là anomaly map tính trên Liquid ROI, không phải segmentation được đánh giá bằng ground truth pixel. Các phương pháp anomaly detection học/khớp dữ liệu bình thường để nhận diện khác biệt, phù hợp khi mẫu dị vật đa dạng và dữ liệu học abnormal không phải đầu vào của bốn model chính. Đây là mô tả pipeline đã triển khai; khả năng tổng quát hóa ngoài phiên quay, tốc độ dây chuyền thực và độ chính xác định vị pixel vẫn là câu hỏi cần thí nghiệm.

## 2. Dataset và phương pháp tổ chức dữ liệu

### 2.1. Quy mô, định dạng và nhãn

`reports/dataset_audit.json` ghi 52 video nguồn, 8.623 frame nguồn và 6.934 frame qua quality gate/đưa vào manifest; không có video zero ROI hoặc stem trùng. Manifest có đúng 6.934 record và 52 `video_id`. Video nguồn là `.MOV`; annotation `source_video` ghi 3.840×2.160 và FPS danh định xấp xỉ 59,9 cho mẫu đã kiểm tra. Đây là số đọc từ metadata/annotation, không phải cam kết mọi video có cùng thông số. Cấu hình discovery loại thư mục quay `Trên xuống`, do đó 52 video là tập nhìn ngang trong run này. Nguồn: `output/phase2_baselines/phase2_roi14_v2/reports/dataset_audit.json`, `dataset/manifest.jsonl`, `annotations_roi14_v2/`, `configs/phase2_baselines.yaml`.

| Nhóm video | Video | Frame được nhận trong manifest | Frame test dương | Frame test âm |
|---|---:|---:|---:|---:|
| bình thường | 20 | 2.713 | 0 | 629 |
| nhỏ đỏ | 8 | 1.052 | 857 | 145 |
| PET+nhiều dị vật | 5 | 711 | 553 | 106 |
| thành chai | 11 | 1.639 | 1.357 | 277 |
| vật thể đen | 8 | 819 | 521 | 296 |
| **Tổng** | **52** | **6.934** | **3.288** | **1.453** |

Hai cột frame test là nhãn của **4.741 frame được chọn để benchmark**, không phải mọi record manifest. Annotation JSON theo video ghi `frame_idx`, `timestamp_ms`, `label` (1 = dị vật nhìn thấy trong Liquid ROI, 0 = không nhìn thấy), `selected`, quality và hình học tham chiếu. Annotation của run hiện hành chứa 6.711 frame được chọn có nhãn nhị phân trên toàn bộ split và 237 bản ghi không chọn có `label=null`; chúng không được dùng làm nhãn benchmark. Trong 4.741 frame test, có 3.288 dương và 1.453 âm. Video nhóm anomaly có thể có frame âm, chẳng hạn nhóm `PET+nhiều dị vật` có 106 frame test âm. Không lan truyền nhãn video xuống từng frame. Nguồn: `annotations_roi14_v2/**/*.json`, `output/model_benchmark/pilot_phase2_roi14_v2/comparison/combined_paired_test_scores.csv`.

Người phụ trách đề tài đã xác nhận toàn bộ nhãn dataset. `label_roles.json` và manifest hiện hành đều ghi `label_status=confirmed`; `verified_by`/`verified_at` trong role mapping không cung cấp chứng cứ kiểm định chuyên gia độc lập. Một số trường ghi chú được kế thừa từ diễn giải cũ, không được dùng để đảo trạng thái nhãn hay chuyển split. Đặc biệt `thành chai` thuộc `test_anomaly` theo `splits.json` hiện hành.

### 2.2. Split và chống rò rỉ

| Split | Video | Frame manifest | Vai trò |
|---|---:|---:|---|
| `train_normal` | 12 | 1.658 | học thống kê/fit từ normal; danh sách lấy mẫu training khóa 274 frame |
| `val_calibration` | 4 | 425 | chọn ngưỡng quyết định, normal |
| `test_normal` | 4 | 630 | test normal; 629 frame vào bảng annotation benchmark |
| `test_anomaly` | 32 | 4.221 | test video anomaly; 4.112 frame có annotation benchmark |
| **Tổng** | **52** | **6.934** | |

Các nhóm `video_id` trong bốn split không giao nhau. `split.seed=42`, 12/4/4 video normal được phân vào train/calibration/test; 32 video anomaly vào test. `train_sampling` đặt tối thiểu 100 ms và tối đa 40 frame/video; artifact `train_samples.json` ghi 274 mẫu, không nên dùng con số cũ trong prose notebook. Phép chia theo video hạn chế leakage frame liền kề giữa train và test, nhưng chưa bảo đảm độc lập phiên quay/camera/bối cảnh. Nguồn: `dataset/splits.json`, `dataset/train_samples.json`, `run_metadata.json`, `configs/phase2_baselines.yaml`.

### 2.3. Độ phủ và giới hạn dữ liệu

8.623 frame nguồn trừ 6.934 frame được nhận bằng 1.689 frame ngoài manifest; các lý do rejection được ghi theo video, có thể cùng xuất hiện nên không cộng số lần lý do như số frame loại. Các lý do chính: ra ngoài inspection zone, mất tracking, chai bị cắt biên, segmentation thất bại. Benchmark gồm toàn bộ 36 video test và 4.741 frame được chọn; cả bốn model đều ghi 0 failed frame. Tỷ lệ dương 69,35% trong frame test là tỷ lệ của tập đã chọn, không đại diện cho tỷ lệ lỗi thực tế trên dây chuyền. Chỉ có bốn video normal test độc lập và các frame trong cùng video tương quan mạnh. Nguồn: `reports/dataset_audit.json`, `output/phase3_frame_benchmark/phase2_roi14_v2/summary.json`, `output/model_benchmark/pilot_phase2_roi14_v2/comparison/comparison_protocol.json`.

## 3. Pipeline tiền xử lý và Liquid ROI

Flow triển khai trong notebook 01, `src/phase1/roi.py`, `src/phase1/adapter.py` và loader Phase 2:

`Video gốc → silhouette chai → pose → temporal tracker → quality gate → chai canonical → mặt nước → hard/soft mask → ROI metadata JSONL → ROI tensor cho model`.

| Bước | Input → output và cách làm | Tham số/điều kiện quan trọng |
|---|---|---|
| Segmentation | Frame BGR giảm tỷ lệ → silhouette chai. `color_backlight` dùng HSV màu đỏ/cam, opening dọc, connected component thân thon; tìm nắp riêng và nối hull. `temporal_median` là lựa chọn đối chứng trong code. | `process_scale=.25`, saturation≥60, value≥25, vertical opening `.06`, giới hạn aspect ratio 1,6–7,0. |
| Pose | Silhouette → tâm, kích thước, góc. Có `minAreaRect` và PCA, run chọn `pose_method=pca`; góc đưa về khoảng `[-90°,90°)`. | `max_abs_angle_deg=30`; PCA giảm đổi góc do cạnh/đường bao không ổn định. |
| Tracking | Pose theo frame → pose làm mượt/track ID. EMA tâm và kích thước/góc, giữ trạng thái ngắn khi detection lỗi. | `smooth_center_alpha=.7`, `smooth_alpha=.3`, tối đa 3 frame mất; confidence≥.35; giới hạn nhảy tâm .12 và góc 12°. Công thức EMA: $z_t=\alpha x_t+(1-\alpha)z_{t-1}$. |
| Gate | Pose và frame → `quality_ok`, `quality_reasons`. Chỉ nhận chai trong vùng quan sát và đủ hiển thị; kiểm tra clip, padding, tracker, mặt nước. | Zone chuẩn hóa `[.12,.08,.88,.92]`, visible ratio≥.95, padding≤.08. Frame lỗi không đưa vào học/chấm điểm như frame normal. |
| Alignment | Frame và mask → chai canonical bằng cùng affine transform quanh pose làm mượt; warp ảnh tuyến tính, mask nearest-neighbor. | Lưới hình học chai `256×512` (W×H), margin rộng .1/cao .04. |
| Liquid level | Chai canonical → vị trí mặt nước. Với backlight màu, theo dõi chuyển tiếp hàng vùng chất lỏng trong silhouette; chế độ median có biến thể Sobel. | Search y `.12–.40`, EMA `.3`, confidence≥.12, giữ tối đa 3 frame khi mất. |
| Liquid masks | Silhouette và mặt nước → hard valid mask loại cổ/mặt nước/đáy/thành, soft weight mask suy giảm sát viền. | Loại vùng mặt nước .04, đáy .14, hard border .08, full soft weight sau .12. |
| Metadata | Hình học, mask/contour, quality, timestamp → `source-roi-v1` JSONL từng frame. | `roi_metadata_path`, SHA256 và `preprocessing_hash` nằm trong manifest. |

**Metadata-first:** run chính dùng `dataset.backend: metadata`, `export_png: false`. `dataset/manifest.jsonl` trỏ tới 52 JSONL trong `dataset/metadata/`; loader `src/phase2/dataset.py`/`src/benchmark/data.py` đọc frame gốc và phục dựng ROI từ transform/mask của JSONL ở kích thước mà model yêu cầu. `roi_path` vắng mặt là hợp lệ. Các PNG từng lưu tại output Phase 1/Phase 2 là artifact debug hoặc pipeline lịch sử, không phải điều kiện để inference run hiện hành. Cần phân biệt chai canonical **hình học** 256×512 W×H, tensor RGB sau chuyển từ BGR và chuẩn hóa ImageNet **H×W=512×256** cho model, và ảnh debug hiển thị. Model dùng `fill_rule=zero` ngoài vùng hợp lệ, kèm support mask ở patch; anomaly map được đưa lại về ROI và mask. Nguồn: notebook 01–03, `configs/phase2_baselines.yaml`, `configs/frame_anomaly_models.yaml`, `docs/ROI_METADATA.md`, `src/phase1/adapter.py`, `src/benchmark/data.py`.

## 4. Các mô hình đã triển khai

| Phương pháp | Học từ normal và nguyên lý | Map/score | Cấu hình run |
|---|---|---|---|
| PaDiM | ResNet18 pretrained, ghép `layer1–3`, chọn 100 chiều; ở từng patch fit mean/covariance có regularization. Không cập nhật backbone bằng gradient. | Khoảng cách Mahalanobis theo patch, nội suy và hard mask; score frame lấy `max`. | `src/phase2/padim_adapter.py`, `src/models/padim/adapter.py`. |
| PatchCore | ResNet18 `layer2–3`; descriptor patch 3×3 được lọc mask, chọn greedy coreset memory bank. Không có epoch SGD cho bank. | Khoảng cách neighbor gần nhất được điều chỉnh bằng trọng số từ 9 neighbors, map nội suy có mask, Gaussian σ=2; `max`. | `src/models/patchcore/{adapter,fit}.py`. |
| EfficientAD | Teacher ResNet18 cố định (`layer2–3`), student PDN và autoencoder toàn cục được tối ưu trên normal; có nhiễu Gaussian patch synthetic từ train normal. **Đây là biến thể repository**, không đồng nhất nguyên xi kiến trúc công bố gốc. | Sai khác teacher–student và autoencoder/student được chuẩn hóa nội bộ theo quantile, kết hợp thành map, Gaussian σ=2; `max`. | `src/models/efficientad/{adapter,fit}.py`. |
| Reverse Distillation | Encoder ResNet18 cố định `layer1–3`, bottleneck one-class và decoder học tái tạo feature multi-scale từ normal. | Cosine distance encoder/decoder theo ba scale, nội suy có mask, Gaussian σ=2; `max`. | `src/models/reverse_distillation/{adapter,fit}.py`. |
| CV Reference | Median cường độ pixel normal và độ lệch robust $1.4826\,\mathrm{MAD}$; intensity cue trọng số 1. | Sai khác chuẩn hóa theo template và mask; `max`. | `src/phase2/cv_reference.py`, `configs/phase2_baselines.yaml`. |
| CV Gradient, CV DoG | Các cue gradient/Sobel và Difference of Gaussians trên cùng pipeline CV. Temporal cue có trong code nhưng tắt ở benchmark để đảm bảo parity frame thưa. | Map cue, `max`, ngưỡng val riêng. | `phase3_frame_benchmark.py`, `src/phase2/cv_reference.py`. |

Phân loại trên là khác biệt **cơ chế học**, không gộp PaDiM/PatchCore vào “training neural network”: PaDiM ước lượng Gaussian từng vị trí, PatchCore xây ngân hàng descriptor, còn EfficientAD/Reverse Distillation cập nhật mạng bằng loss. Pretrained source ghi trong checkpoint/protocol là `torchvision.models.ResNet18_Weights.DEFAULT`; không có bằng chứng model bốn nhánh được pretrained trực tiếp trên chai. Notebook 05–07 lần lượt nêu phương pháp tham chiếu [PatchCore — Roth et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html), [EfficientAD — Batzner et al., WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html), và [Reverse Distillation — Deng & Li, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Deng_Anomaly_Detection_via_Reverse_Distillation_From_One-Class_Embedding_CVPR_2022_paper.html). Ba liên kết này là tham chiếu ghi trong notebook; triển khai thực tế được trích từ source repository thay vì suy từ paper. Không tìm thấy trích dẫn bài báo PaDiM gốc trong nguồn run đã kiểm tra, nên tài liệu không gán một tham chiếu suy đoán. Heatmap của cả bốn cần ground truth mask pixel để đo localization.

## 5. Training, fitting và calibration theo mô hình

Mọi model chính dùng input RGB H×W=512×256, zero fill, normal-only training; threshold frame được khóa từ 425 frame thuộc bốn video `val_calibration` normal, pooling `max`, quantile mục tiêu .99. Ngưỡng **đang dùng** là trung bình bốn quantile .99 tính riêng từng video (`video_mean`), không phải quantile gộp 425 frame. Vì thế empirical exceed rate trên chính val có thể lớn hơn 1%; đây không phải sai số số học. Nguồn: `configs/frame_anomaly_models.yaml`, từng `calibration.json`, `src/benchmark/calibration.py`.

### 5.1. PaDiM

Embedding từ ResNet18 `layer1–3` được căn về lưới patch 128×64 và chọn 100 chiều với seed 1024. Với patch $p$, fit $\mu_p$ và $\Sigma_p+\epsilon I$ trên normal; map $d_p(x)=\sqrt{(x_p-\mu_p)^T(\Sigma_p+\epsilon I)^{-1}(x_p-\mu_p)}$. `epsilon=.01`, patch support tối thiểu .5, valid ratio tối thiểu .5; checkpoint metadata ghi 3.030/8.192 patch được hỗ trợ. `gaussian_sigma=0`, không làm mờ baseline chính. Metadata benchmark ghi adapter đã tái dùng `padim_stats.pt` của Phase 2 và parity trên 5 frame có sai khác tối đa 0 **tại lúc export**. Bản checkpoint hiện có trên đĩa không còn khớp SHA256 đã ghi, xem §10; không diễn giải parity lịch sử như kiểm định bản tensor hiện tại. Nguồn: `src/phase2/padim_adapter.py`, `output/model_benchmark/pilot_phase2_roi14_v2/padim/padim_phase2_run_02/checkpoint/checkpoint_meta.json`.

| Thuộc tính | Giá trị |
|---|---|
| Model/run | PaDiM / `padim_phase2_run_02` trong study `pilot_phase2_roi14_v2` |
| Backbone/pretrained | ResNet18 / `torchvision.models.ResNet18_Weights.DEFAULT` |
| Input; train | 512×256 H×W; danh sách train khóa 274 frame/12 video; checkpoint còn ghi thống kê từ 439 ROI normal, xem §10 |
| Batch; epochs/steps; optimizer/LR | Phase 2 config batch 16; fitting Gaussian, không có epoch/optimizer; thời lượng fitting: **Không có số liệu được ghi nhận** |
| Device | CPU trong provenance benchmark |
| Checkpoint/selection | `output/phase2_baselines/phase2_roi14_v2/artifacts/padim_stats.pt`; metadata ghi export/parity-check tại thời điểm benchmark, nhưng SHA256 bản tensor hiện tại khác protocol |
| Calibration/threshold/pooling | 425 frame/4 video normal; `video_mean(q=.99)`; **17.002988**; `max` |
| Test | 4.741 frame/36 video; 0 failed |

### 5.2. PatchCore

Feature `layer2–3` được ghép thành descriptor 384 chiều, tổng hợp cục bộ kernel 3×3 và loại patch không đủ mask support. 198.626 candidate patch normal được coreset greedy k-center (có chiếu ngẫu nhiên trong code) xuống 8.192 vector; tỷ lệ cấu hình .1 bị chặn bởi `max_memory_bank_size=8192`. Khi inference, khoảng cách Euclidean nhỏ nhất tới bank được nhân với hệ số tính từ 9 nearest neighbors trước khi thành patch score; nội suy có mask và Gaussian smoothing tạo map pixel. Bank chiếm ước tính 12 MB; tập feature thô ước tính 822 MB theo checkpoint, cho thấy chi phí fitting/bộ nhớ khác với kích thước bank sau chọn. Nguồn: `src/models/patchcore/adapter.py`, checkpoint meta.

| Thuộc tính | Giá trị |
|---|---|
| Model/run | PatchCore / `patchcore_run_01` |
| Backbone/pretrained | ResNet18 `layer2–3` / torchvision DEFAULT |
| Input; train | 512×256; 274 frame/12 video |
| Batch; epochs/steps; optimizer/LR | Batch 16; xây bank/coreset, không có epoch hay optimizer gradient |
| Device; training duration | CUDA; **Không có số liệu thời lượng fitting được ghi nhận** (`runtime_seconds` trong protocol là phiên chấm điểm) |
| Checkpoint/selection | `output/model_benchmark/pilot_phase2_roi14_v2/patchcore/patchcore_run_01/checkpoint/patchcore_memory_bank.pt`; coreset 8.192 vector |
| Calibration/threshold/pooling | 425 frame/4 video normal; `video_mean(q=.99)`; **3.130667**; `max` |
| Test | 4.741 frame/36 video; 0 failed |

### 5.3. EfficientAD

Teacher ResNet18 cố định, student PDN xuất hai nhánh và autoencoder có latent 128, output 192 channel. Fit 213 ROI thuộc 9 train video bằng AdamW theo cấu hình learning rate .001, weight decay $10^{-5}$; 61 ROI từ 3 train video còn lại dùng thống kê chuẩn hóa map nội bộ (q=.90/.995), tách khỏi val/test. Loss gồm teacher–student hard mining q=.99 kết hợp mean, penalty trên patch nhiễu synthetic, teacher–autoencoder và student–autoencoder; code là nguồn xác định các hạng loss, không nên gọi đó là công thức chính xác của paper gốc. Checkpoint ghi loss tổng giảm từ 4.015 ở bước 1 xuống 1.109 ở bước 1.200; checkpoint là trạng thái cuối theo số bước cấu hình, không có lựa chọn dựa test. Nguồn: `src/models/efficientad/adapter.py`, checkpoint meta.

| Thuộc tính | Giá trị |
|---|---|
| Model/run | EfficientAD / `efficientad_run_01` |
| Backbone/pretrained | Teacher ResNet18 `layer2–3` / torchvision DEFAULT; student PDN, autoencoder |
| Input; train | 512×256; 274 frame/12 train video, trong đó fit 213/9 và internal normalization 61/3 |
| Batch; steps; optimizer/LR | 8; 1.200 bước; AdamW theo `src/models/efficientad/adapter.py`; LR .001, weight decay $10^{-5}$ |
| Device; training duration | CUDA; **Không có số liệu thời lượng training được ghi nhận** |
| Checkpoint/selection | `output/model_benchmark/pilot_phase2_roi14_v2/efficientad/efficientad_run_01/checkpoint/efficientad_weights.pt`; bước cuối 1.200 |
| Calibration/threshold/pooling | 425 frame/4 video normal; `video_mean(q=.99)`; **0.642879**; `max` |
| Test | 4.741 frame/36 video; 0 failed |

### 5.4. Reverse Distillation

Encoder đóng băng, bottleneck 256 channel và decoder đảo chiều học tái tạo feature ở lưới 128×64, 64×32, 32×16. Loss là trung bình khoảng cách cosine có mask theo ba scale. Pha chọn epoch dùng 229 ROI/10 train video để fit và 45 ROI/2 train video độc lập để monitor; `best_epoch=30/30`, monitor cosine loss .05007. Pha sau refit decoder trên toàn bộ 274 ROI/12 video đúng 30 epoch; không dùng val calibration/test để chọn checkpoint. Diagnostic trên normal ghi tỷ số điểm vành biên/nội vùng 1,5522, gợi ý cần xem lỗi biên nhưng chưa đo nguyên nhân. Nguồn: `src/models/reverse_distillation/adapter.py`, checkpoint meta.

| Thuộc tính | Giá trị |
|---|---|
| Model/run | Reverse Distillation / `reverse_distillation_run_01` |
| Backbone/pretrained | Encoder ResNet18 `layer1–3` / torchvision DEFAULT; bottleneck + decoder |
| Input; train | 512×256; 274 frame/12 video; pha monitor 229/10 và 45/2 |
| Batch; epochs; optimizer/LR | 8; 30 epoch; AdamW, LR .002, weight decay $10^{-5}$ |
| Device; training duration | CUDA; **Không có số liệu thời lượng training được ghi nhận** |
| Checkpoint/selection | `output/model_benchmark/pilot_phase2_roi14_v2/reverse_distillation/reverse_distillation_run_01/checkpoint/reverse_distillation_weights.pt`; chọn epoch nội bộ rồi refit |
| Calibration/threshold/pooling | 425 frame/4 video normal; `video_mean(q=.99)`; **0.231128**; `max` |
| Test | 4.741 frame/36 video; 0 failed |

## 6. Thiết kế benchmark và phương pháp đánh giá

Notebook 03 thực hiện benchmark CV/PaDiM theo annotation; notebook 04 thực hiện so sánh PaDiM, PatchCore, EfficientAD, Reverse Distillation và baseline CV; notebook 05–07 fit/calibrate/score từng model. `src/benchmark/comparison.py` kiểm tra protocol, hash, split match full path, preprocessing và cặp `(video, frame_idx)` trước khi ghép. `combined_paired_test_scores.csv` có 4.741 khóa frame cho mỗi model, annotation digest `3742d61218124136302031e9873b91db98aa9c1462f34bda7b4c494d929abf88`; manifest/split/preprocessing/train hashes khớp giữa bốn protocol. Failed frame được ghi riêng và không được ngầm biến thành âm tính; run này 0 failed. Nguồn: `output/model_benchmark/pilot_phase2_roi14_v2/comparison/comparison_protocol.json`, từng `protocol.json`, `src/benchmark/{comparison,protocol,data}.py`.

Với score map $A(x,y)$ và hard mask $M$, score frame chính $s=\max_{M(x,y)>0}A(x,y)$, quyết định $\hat y=\mathbf1[s\geq\tau]$. `top_k=50` và top 1% được xuất phục vụ phân tích nhưng không thay pooling chính. Bottle-level dùng cực đại frame score trong observation window và ngưỡng bottle riêng. Latency là thời gian `predict` với `perf_counter`; với CUDA có synchronize trước/sau. Nó không đại diện toàn bộ chu trình đọc video, tracking và điều khiển băng chuyền. Nguồn: `src/benchmark/scoring.py`, `src/phase2/scoring.py`, từng protocol.

Với TP, FP, FN, TN theo **frame**: $\mathrm{Accuracy}=(TP+TN)/N$, $\mathrm{Precision}=TP/(TP+FP)$, $\mathrm{Recall}=TP/(TP+FN)$, $\mathrm{Specificity}=TN/(TN+FP)$, $F_1=2PR/(P+R)$, $\mathrm{BalancedAccuracy}=(\mathrm{Recall}+\mathrm{Specificity})/2$, và $\mathrm{FP/1000}=1000FP/(FP+TN)$. AUROC đo xếp hạng qua ROC; AUPRC ở bảng là Average Precision từ score liên tục. Recall tại specificity cố định là một phép phân tích ranking khác với recall tại ngưỡng khóa; không được dùng ngưỡng suy từ test để tuyên bố vận hành triển khai. Accuracy dễ bị prevalence test chi phối; recall cao có thể đi kèm loại nhầm normal. Với chất lượng sản phẩm, FN có thể bỏ lọt dị vật, còn FP gây loại bỏ/kiểm tra thủ công tốn kém; lựa chọn cần nêu điểm vận hành và chi phí của hai lỗi.

Bootstrap ghép cặp lấy lại **video** (1.000 lần, seed 2026), giữ các frame của video trong cùng cluster, rồi tính percentile CI 95% cho từng model và hiệu số model trừ PaDiM. Cách này phản ánh tương quan frame tốt hơn resampling từng frame, nhưng chỉ 36 video test và bốn video normal test khiến CI specificity vẫn có thể rộng. CI không thay thế untouched holdout phiên quay mới. Nguồn: `src/benchmark/metrics.py`, `comparison_protocol.json`.

## 7. Kết quả thực nghiệm

**Phạm vi Bảng A–H:** cùng 4.741 frame/36 video test (`test_normal` 4 video, `test_anomaly` 32 video), 3.288 dương/1.453 âm; threshold khóa trên val normal. Số thập phân làm tròn để đọc, giá trị đầy đủ ở CSV nguồn. Bốn ma trận nhầm lẫn đã đối chiếu lại trực tiếp từ `test_frame_scores.csv`; `pred` khớp phép so `score >= threshold`. Nguồn chính: `output/model_benchmark/pilot_phase2_roi14_v2/comparison/`.

### Bảng A — Bốn model chính, frame-level

| Model | TP | FP | FN | TN | Recall | Specificity | Precision | F1 | AUROC | AUPRC | Balanced accuracy | Mean latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PaDiM | 2.399 | 113 | 889 | 1.340 | .7296 | .9222 | .9550 | .8272 | .8841 | .9472 | .8259 | 191.97 |
| PatchCore | 2.311 | 112 | 977 | 1.341 | .7029 | .9229 | .9538 | .8093 | .8659 | .9468 | .8129 | 27.77 |
| EfficientAD | 2.292 | 414 | 996 | 1.039 | .6971 | .7151 | .8470 | .7648 | .8238 | .9217 | .7061 | 28.95 |
| Reverse Distillation | 2.297 | 64 | 991 | 1.389 | .6986 | .9560 | .9729 | .8132 | .8831 | .9539 | .8273 | 25.53 |

### Bảng B — Baseline CV trên cùng frame

| Model | TP | FP | FN | TN | Recall | Specificity | F1 | AUROC | AUPRC | Mean latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CV Reference/intensity | 769 | 29 | 2.519 | 1.424 | .2339 | .9800 | .3764 | .6446 | .8280 | 5.15 |
| CV Gradient | 1.368 | 525 | 1.920 | 928 | .4161 | .6387 | .5281 | .5691 | .7225 | Không có số liệu được ghi nhận trong bảng so sánh |
| CV DoG | 1.824 | 413 | 1.464 | 1.040 | .5547 | .7158 | .6603 | .6552 | .7729 | Không có số liệu được ghi nhận trong bảng so sánh |

Nguồn: `cv_baseline_frame_metrics.csv`. Baseline intensity có specificity cao nhất toàn bộ bảng, nhưng bỏ sót 2.519/3.288 frame dương. Các cue Gradient/DoG được so trên cùng frame nhưng không có mean latency trong CSV so sánh.

### Bảng C — Calibration

| Model | Frame threshold `video_mean(q=.99)` | Quantile gộp tham chiếu | Bottle threshold | Frame val | Video val | Tỷ lệ vượt ngưỡng trên val |
|---|---:|---:|---:|---:|---:|---:|
| PaDiM | 17.002988 | 23.976803 | 25.864990 | 425 | 4 | .0729 |
| PatchCore | 3.130667 | 3.547574 | 3.853777 | 425 | 4 | .0753 |
| EfficientAD | .642879 | .691061 | .737726 | 425 | 4 | .0588 |
| Reverse Distillation | .231128 | .326021 | .341452 | 425 | 4 | .0776 |

Nguồn: `output/model_benchmark/pilot_phase2_roi14_v2/<model>/<run>/calibration.json`. Ngưỡng bottle không được dùng cho Bảng A. Quy tắc `video_mean` có thể chấp nhận nhiều hơn 1% frame val vượt ngưỡng dù quantile mỗi video là .99.

### Bảng D — Theo nhóm video, TP/FN trên frame dương; FP trên frame âm

| Nhóm (video; dương/âm) | PaDiM TP/FN/FP | PatchCore TP/FN/FP | EfficientAD TP/FN/FP | Reverse Distillation TP/FN/FP |
|---|---:|---:|---:|---:|
| PET+nhiều dị vật (5; 553/106) | 406/147/8 | 387/166/0 | 473/80/72 | 249/304/0 |
| nhỏ đỏ (8; 857/145) | 525/332/0 | 471/386/0 | 215/642/0 | 563/294/0 |
| thành chai (11; 1.357/277) | 1.098/259/90 | 1.074/283/64 | 1.236/121/211 | 1.103/254/31 |
| vật thể đen (8; 521/296) | 370/151/14 | 379/142/2 | 368/153/11 | 382/139/3 |
| bình thường (4; 0/629) | 0/0/1 | 0/0/46 | 0/0/120 | 0/0/30 |

Nguồn: `primary_by_category.csv`. “Dị vật nhỏ” chưa được đo bằng kích thước vật thể/pixel mask, nên nhóm `nhỏ đỏ` chỉ là proxy theo tên nhóm; Reverse Distillation đạt 563/857 dương, EfficientAD 215/857. Bảng cho thấy phân bố lỗi thay đổi theo nhóm và cả frame âm trong video anomaly.

### Bảng E — Video khó tiêu biểu

| Model | Video | Frame dương/âm | FN | FP | Diễn giải giới hạn |
|---|---|---:|---:|---:|---|
| PaDiM | `thành chai/IMG_0998.MOV` | 123/66 | 123 | 1 | Bỏ sót toàn bộ frame dương được chọn của video này. |
| PaDiM | `thành chai/IMG_0991.MOV` | 126/58 | 55 | 58 | Có cả bỏ sót và báo nhầm lớn trong một video. |
| PatchCore | `bình thường/IMG_0957.MOV` | 0/128 | 0 | 39 | Nhiều báo nhầm trên một normal video. |
| EfficientAD | `bình thường/IMG_0957.MOV` | 0/128 | 0 | 117 | Báo nhầm chi phối specificity. |
| EfficientAD | `nhỏ đỏ/IMG_0971.MOV` | 180/0 | 151 | 0 | Bỏ sót nhiều frame dị vật nhỏ. |
| Reverse Distillation | `PET+nhiều dị vật/IMG_0985.MOV` | 192/6 | 124 | 0 | Kém ở một video PET nhiều dị vật. |
| Reverse Distillation | `thành chai/IMG_0998.MOV` | 123/66 | 122 | 2 | Khó chung với PaDiM. |

Nguồn: `primary_by_video_diagnostic.csv`. Đây là chẩn đoán tương quan theo video, không phải chứng minh nguyên nhân vật lý; xem frame/heatmap trước khi quy lỗi cho phản xạ hay ROI.

### Bảng F — Hiệu suất và tài nguyên được ghi nhận

| Model | Mean / median latency model ms | Thời gian score run s | Fitting/training time | Bộ nhớ/checkpoint có chứng cứ |
|---|---:|---:|---|---|
| PaDiM | 191.97 / không ghi trong protocol benchmark | 0 trong provenance export, không phải thời gian inference | Không có số liệu được ghi nhận | checkpoint thống kê, 3.030 supported patches; VRAM/RAM không ghi |
| PatchCore | 27.77 / xem protocol | 147.748 | Không có số liệu được ghi nhận | raw patch features ước tính 822 MB, coreset ước tính 12 MB |
| EfficientAD | 28.95 / 25.77 | 345.734 | Không có số liệu được ghi nhận | VRAM/model size không ghi |
| Reverse Distillation | 25.53 / 20.34 | 204.477 | Không có số liệu được ghi nhận | VRAM/model size không ghi |

Nguồn: `primary_provenance_table.csv`, từng `protocol.json`, checkpoint meta. So sánh latency CPU PaDiM với CUDA của ba model còn lại không tách được tác động thuật toán khỏi phần cứng. Các thời gian score run gồm overhead của vòng chấm điểm và không phải training duration.

### Bảng G — CI 95% và hiệu số ghép cặp

| Model | Recall CI | Specificity CI | Balanced accuracy CI | AUPRC CI | Δ balanced accuracy so PaDiM (CI) |
|---|---:|---:|---:|---:|---:|
| PaDiM | [.622,.831] | [.800,.987] | [.745,.890] | [.890,.981] | — |
| PatchCore | [.589,.807] | [.811,.996] | [.739,.877] | [.900,.978] | −.0130 [−.0672,.0497] |
| EfficientAD | [.566,.817] | [.485,.898] | [.578,.815] | [.860,.965] | −.1199 [−.2432,−.0151] |
| Reverse Distillation | [.585,.807] | [.924,.986] | [.770,.885] | [.915,.980] | +.00135 [−.0409,.0637] |

CI tính bootstrap theo 36 video, 1.000 replicate. Hiệu số PatchCore−PaDiM recall −.0268 [−.0563,−.0011]; EfficientAD−PaDiM specificity −.2072 [−.4238,−.0375]. Hiệu số Reverse Distillation−PaDiM AUPRC +.0067 [−.0167,.0429] chứa 0; do đó không tuyên bố hơn hẳn theo AUPRC. Nguồn: `primary_cluster_ci.csv`, `primary_paired_differences.csv`.

### Bảng H — Giao nhau false negatives so với PaDiM

| Model | PaDiM FN | PaDiM FN được model bắt lại | PaDiM TP bị model bỏ sót | FN chung | FP chung |
|---|---:|---:|---:|---:|---:|
| PatchCore | 889 | 131 | 219 | 758 | 22 |
| EfficientAD | 889 | 286 | 393 | 603 | 78 |
| Reverse Distillation | 889 | 154 | 256 | 735 | 14 |

Số frame “bắt lại” không chứng minh model mới tốt hơn tổng thể: EfficientAD cứu 286 FN của PaDiM nhưng mất 393 TP cũ và có 414 FP. Nguồn: `primary_error_overlap_vs_padim.csv`, `combined_paired_test_scores.csv`. Gallery cùng frame trong notebook 04 và `comparison/inspection/` hỗ trợ kiểm tra định tính; `frame_visualization.py` dựng ROI/heatmap từ video và metadata.

### Kết quả bottle-level đã có

Phase 2 `reports/metrics.json` và `bottle_scores.csv` ghi **36 observation windows/chai** (32 anomaly, 4 normal): PaDiM TP=23, FP=0, FN=9, TN=4; recall=.71875, specificity=1; CV Reference TP=16, FP=1, FN=16, TN=3; recall=.5, specificity=.75. PaDiM bottle AUROC/AUPRC được ghi 1,0 trên 36 chai của run này, song chỉ bốn negative bottle và sự khác biệt giữa ranking với điểm ngưỡng khiến không thể suy rộng. Đây là artifact **Phase 2 bottle-level** với threshold bottle 25.86499/21.38136, không gộp vào Bảng A frame-level hoặc gán là metric bottle cho ba model mới. Nguồn: `output/phase2_baselines/phase2_roi14_v2/reports/{metrics.json,bottle_scores.csv}`; các trường prose kế thừa trong `metrics.json` không đại diện trạng thái nhãn hiện hành.

## 8. So sánh, phân tích và lựa chọn mô hình

Trong bốn model chính ở ngưỡng đã khóa, PaDiM có recall cao nhất (.7296) và F1 cao nhất (.8272); Reverse Distillation có specificity cao nhất (.9560), FP ít nhất (64), AUPRC cao nhất (.9539), balanced accuracy nhỉnh nhất (.8273) và mean latency CUDA thấp nhất (25,53 ms). PaDiM có AUROC cao nhất (.8841), sát Reverse Distillation (.8831). Nếu tính mọi baseline, CV Reference có specificity .9800 và chỉ 29 FP, đổi lại recall .2339. Những cực trị này là giá trị điểm trên study pilot, không tự động là khác biệt có ý nghĩa thống kê: CI hiệu số balanced accuracy và AUPRC giữa Reverse Distillation và PaDiM chứa 0.

**Khuyến nghị có điều kiện:** dùng Reverse Distillation làm ứng viên vận hành khi chi phí báo nhầm lớn và có GPU tương tự môi trường benchmark; dùng PaDiM làm đối chứng ưu tiên recall khi có thể chấp nhận 113 FP/1.453 frame âm, đồng thời đo lại trên cùng device trước khi kết luận tốc độ. Tỷ lệ FP/1.000 frame âm: PaDiM 77,77; PatchCore 77,08; EfficientAD 284,93; Reverse Distillation 44,05. Các khuyến nghị này chưa là quyết định triển khai dây chuyền vì thiếu đo latency end-to-end, cost matrix và holdout mới. PatchCore nhanh hơn PaDiM trong môi trường hiện tại nhưng recall thấp hơn; hiệu số recall ghép cặp có CI âm sát 0. EfficientAD cho 473/553 TP ở nhóm PET nhưng specificity tổng thể .7151 và 120 FP riêng trên normal video `IMG_0957.MOV`.

Theo tên nhóm `nhỏ đỏ`, Reverse Distillation bắt 563/857 frame dương, PaDiM 525/857; không thể khẳng định model nào tốt cho **mọi dị vật nhỏ** khi không có kích thước object annotation. Bất kỳ lý giải về bọt khí, biên chai hoặc phản xạ là giả thuyết cần xác nhận bằng gallery/annotation chi tiết. Nguồn số liệu: Bảng A, D, E, G, H.

## 9. Kiến trúc tổng thể và luồng xử lý

```mermaid
flowchart LR
    V[Video MOV nhìn ngang] --> P[Phase 1: segmentation, pose, tracking, gate, Liquid ROI JSONL]
    V --> A[Annotation frame: selected, label 0/1]
    P --> M[Manifest và provenance hashes]
    A --> S[Split theo video]
    M --> S
    S --> T[train_normal: 12 video, 274 mẫu]
    S --> C[val_calibration: 4 video, 425 frame]
    S --> E[test: 36 video, 4741 frame]
    T --> P1[PaDiM Gaussian]
    T --> P2[PatchCore coreset]
    T --> P3[EfficientAD teacher/student/AE]
    T --> P4[Reverse Distillation encoder/decoder]
    P1 --> C
    P2 --> C
    P3 --> C
    P4 --> C
    C --> L[Ngưỡng khóa theo video_mean q0.99]
    E --> I[Phục dựng ROI từ video + JSONL]
    I --> B[Score, mask, pooling max, latency]
    L --> B
    B --> R[Ghép cặp frame, metric, CI bootstrap theo video, phân tích lỗi]
```

```mermaid
flowchart TB
    X[ROI RGB + valid mask] --> F[ResNet18 pretrained]
    F --> A[PaDiM: mean/cov từng patch → Mahalanobis]
    F --> B[PatchCore: descriptor → coreset → nearest neighbor]
    F --> C[EfficientAD: teacher cố định → student/AE → sai khác chuẩn hóa]
    F --> D[Reverse Distillation: encoder cố định → bottleneck/decoder → cosine distance]
    A --> H[Anomaly map có mask]
    B --> H
    C --> H
    D --> H
    H --> P[Max score → ngưỡng val → quyết định frame]
```

Sơ đồ là kiến trúc logic; `src/benchmark/data.py` phục dựng ROI khi train/inference, không cần một kho PNG canonical cố định. Nguồn: notebook 01–07, `src/phase1/`, `src/phase2/`, `src/models/`, `src/benchmark/`, `scripts/`.

## 10. Kiểm tra tính hợp lệ, giới hạn và hướng phát triển

### 10.1. Đối chiếu run và mâu thuẫn

| Kiểm tra | Kết quả và cách diễn giải |
|---|---|
| Run/study | `configs/phase2_baselines.yaml` chọn `phase2_roi14_v2`; `configs/frame_anomaly_models.yaml` chọn `pilot_phase2_roi14_v2`. Bốn protocol đều ghi cùng run và 4.741 frame/36 video. Các thư mục `phase2_run_02`, `pilot_phase2_run_02`, `phase2_metadata_v1` là run khác/lịch sử, không trộn metric. |
| Hash provenance | `full_config_hash=83f115b52178802b9f7c864ed870f0f741c78a26a606510d35e71a0c5e4cc967`; `manifest_hash=bb3b7dca229c7891a9984f0dff6abdaf96799dcc4d6e1c5ea7b85f31272d05ba`; `splits_hash=c9d13c965ff2380ea81c100e36643b9f531559ff0062130e246a055180b3fb15`; `preprocessing_hash=3a0b39b26516813c9d1c66a688e1cadf227e11619588d9885d34079b4535a080`; `train_samples_hash=955e0844176c98386284ca7a59e72cc033cc741822488a4c26e8148375ceed07`. Chúng khớp protocol bốn model. |
| Annotation và split | 52 video split không giao; `thành chai` ở test anomaly. Digest annotation trong model protocol khớp; nhãn video được confirmed, frame label lấy annotation. 6.934 record manifest khác 6.711 frame annotation selected và 4.741 frame test vì phạm vi khác nhau. |
| PaDiM threshold Phase 3 so với benchmark 04 | `output/phase3_frame_benchmark/phase2_roi14_v2/summary.json` dùng threshold PaDiM ~23.9768 (quantile gộp Phase 2), bảng Phase 3 cho TP=1.461/FP=64/FN=1.827/TN=1.389. Benchmark 04 dùng threshold **17.00299** (`video_mean` cùng chính sách bốn model), cho TP=2.399/FP=113/FN=889/TN=1.340. Score liên tục có AUROC/AUPRC giống nhau; khác biệt ma trận là do threshold. Bảng A dùng benchmark 04, không tráo hai ma trận. |
| PaDiM checkpoint hiện tại | Protocol, calibration và `checkpoint_meta.json` ghi SHA256 `5c869c5b917e5b87e113d70b7a6fc629ecf1d0c92b0b75a457b214cc385474aa`, nhưng SHA256 tính lại từ `artifacts/padim_stats.pt` hiện có là `f9f75c15e84c16cb5ed50a6ae90ed9c0945bb9f35c6e56b091b45cb39c97e015`. Folder benchmark PaDiM chỉ lưu checkpoint metadata, không có bản tensor dự phòng. Score CSV PaDiM vẫn khớp hash protocol và ma trận nhầm lẫn, nên Bảng A mô tả kết quả **đã lưu**; chưa thể xác minh tái lập inference từ tensor PaDiM hiện tại. Không thay checkpoint hay chạy lại model. |
| PaDiM train count | `run_metadata.json` và danh sách training khóa ghi 274 mẫu/12 video; checkpoint metadata PaDiM ghi `train_samples_count=274` nhưng `internal_normalization_note` nói mean/cov trên 439 ROI. Đây là hai trường metadata không thể đồng nhất nếu coi cùng tập fit; không suy đoán tập nào thực sự sinh tensor checkpoint khi chưa truy lại fitting log/tensor. |
| Ghi chú cũ | `label_roles.json`, `reports/metrics.json` và `comparison_protocol.json` còn các đoạn prose kế thừa về phạm vi/lịch sử 25 video, 3.107 frame. Trường số cấu trúc của run hiện hành và score CSV xác nhận 36 video/4.741 frame; prose cũ không đổi nhãn confirmed hoặc kết quả study pilot. |
| Coverage/failure | `phase3` ghi `preprocessing_mismatch_videos=[]`, 0 failed; model protocol và coverage đều ghi 36 video test, 4.741 frame. File `failed_frames.csv` vẫn được giữ làm hợp đồng lỗi. |

`run_metadata.json` cũng ghi `code_revision=0cc9f...`, trong khi model protocol có commit code khác nhau do các thời điểm score/export. Hash **dữ liệu/cấu hình** mới là điều kiện ghép cặp đã kiểm tra; không gọi các commit khác nhau là cùng phiên bản source. Nguồn: run metadata, từng protocol, `comparison_protocol.json`, `phase3.../summary.json`.

### 10.2. Giới hạn suy luận và công việc tiếp theo

Study hiện là **pilot**. Tập test đã từng được xem để phân tích lỗi theo ghi chú protocol; cần video/phiên quay holdout mới, giữ kín trong lựa chọn model/ngưỡng, trước khi công bố claim tổng quát. Chỉ 52 video nguồn, bốn normal test video, cùng điều kiện backlight và tương quan frame; CI bootstrap theo video vẫn không mô hình hóa đầy đủ thay đổi camera, ánh sáng, chất lỏng, góc quay hay ngày sản xuất. Tiền xử lý có 1.689 frame không vào manifest; đánh giá hiện điều kiện hóa trên ROI hợp lệ, nên chưa đo tỷ lệ bỏ lọt do quality gate trong hệ thống end-to-end. Tên nhóm không thay thế annotation kích thước/loại dị vật chi tiết; bản đồ nhiệt chưa có pixel mask ground truth. Các kết quả latency model trên CPU/CUDA khác nhau và chưa gồm toàn pipeline; không đủ chứng cứ gọi hệ thống real-time ở tốc độ băng chuyền thực. Nguồn: dataset audit, benchmark protocol, bảng kết quả và source loader.

Các bước nghiên cứu tiếp: thu holdout theo phiên/camera/chất lỏng, tăng normal video độc lập, đo ROC/PR theo cost vận hành và bottle-level cho đủ bốn model trên cùng protocol, kiểm định pixel localization bằng mask dị vật, đo throughput/latency end-to-end và error budget quality gate, thử ánh sáng/ROI ablation có kiểm soát. Đây là **đề xuất**, chưa phải thí nghiệm hoàn thành.

## 11. Kết luận và thông tin cho AI viết báo cáo

Pipeline đã triển khai segmentation–tracking–canonical Liquid ROI metadata-first; train normal-only; hiệu chỉnh threshold val normal; inference frame-level cho bốn model và ba baseline CV; so sánh paired trên 4.741 frame/36 video cùng bộ nhãn, kèm video bootstrap và phân tích lỗi. PaDiM dẫn recall trong bốn model (.7296). Reverse Distillation có FP ít nhất (64), specificity .9560 và balanced accuracy .8273; hiệu số balanced accuracy so PaDiM không rõ khác biệt theo CI. Vì vậy Reverse Distillation là ứng viên khi ưu tiên giảm báo nhầm; PaDiM là đối chứng khi ưu tiên recall. Không có chứng cứ để khẳng định model thắng tuyệt đối hoặc generalization ngoài study pilot.

### Research facts for report generation

1. **Nhãn:** dataset hiện hành confirmed theo người phụ trách; frame 0/1 là annotation thực tế, không suy từ thư mục/video. Không có bằng chứng kiểm định độc lập của chuyên gia.
2. **Run:** `phase2_roi14_v2`; study `pilot_phase2_roi14_v2`; metadata backend `source-roi-v1`, JSONL hình học và video gốc, model tensor 512×256 H×W.
3. **Dataset:** 52 video, 8.623 source frames, 6.934 accepted manifest frames. Split 12/4/4/32 video train normal/val normal/test normal/test anomaly; 274 normal training samples khóa.
4. **Test frame:** 36 video, 4.741 frame annotation selected, 3.288 positive và 1.453 negative; 0 failed. Frame liền kề không độc lập.
5. **Calibration:** 425 normal frame/4 video; `max` pooling, threshold frame là mean của quantile .99 từng video; bốn threshold lần lượt 17.002988, 3.130667, .642879, .231128.
6. **Model result:** PaDiM TP/FP/FN/TN 2399/113/889/1340; PatchCore 2311/112/977/1341; EfficientAD 2292/414/996/1039; Reverse Distillation 2297/64/991/1389.
7. **So sánh:** PaDiM recall .7296; Reverse Distillation specificity .9560, AUPRC .9539, balanced accuracy .8273; paired CI của chênh lệch balanced accuracy Reverse Distillation−PaDiM chứa 0.
8. **Bottle:** Phase 2 PaDiM 23/0/9/4 và CV Reference 16/1/16/3 trên 36 chai; đây là đánh giá bottle riêng, không phải Bảng A.
9. **Giới hạn:** pilot, tập test đã được xem để phân tích lỗi, chỉ bốn normal test video, thiếu pixel mask, chưa đo end-to-end/holdout mới. PaDiM tensor hiện có khác checkpoint SHA256 ghi trong protocol, nên kết quả đã lưu chưa thể tái lập bằng đúng bản tensor này. Các trường prose cũ của artifact không thay đổi trạng thái nhãn confirmed.

### Source registry

| Nguồn trong `kien/` | Vai trò |
|---|---|
| `notebooks/01_dynamic_liquid_roi_phase1.ipynb` | Flow preprocessing, debug và output ROI metadata. |
| `notebooks/02_canonical_anomaly_baselines_phase2.ipynb` | Dataset canonical, split, CV/PaDiM Phase 2; một số prose lịch sử cần đối chiếu artifact. |
| `notebooks/03_full_frame_level_benchmark.ipynb` | Benchmark Phase 3 CV/PaDiM theo annotation, confusion/ROC/PR. |
| `notebooks/04_frame_level_model_comparison.ipynb` | So sánh ghép cặp bốn model, baseline CV, bootstrap và gallery. |
| `notebooks/05_patchcore_frame_benchmark.ipynb`, `06_efficientad_frame_benchmark.ipynb`, `07_reverse_distillation_frame_benchmark.ipynb` | Fit, calibration, score, output và hình minh họa từng model. |
| `configs/phase2_baselines.yaml`, `configs/frame_anomaly_models.yaml` | Run/study, preprocessing, split, model hyperparameters và benchmark protocol. |
| `src/phase1/`, `src/phase2/`, `src/models/`, `src/benchmark/` | Thuật toán ROI, loader, model, calibration, scoring, protocol, metrics và so sánh. |
| `scripts/phase2/`, `scripts/models/`, `phase3_frame_benchmark.py`, `frame_model_comparison.py`, `frame_visualization.py`, `annotate_frames.py`, `migrate_annotations_bottom_roi.py` | Entry point audit/export/fit/score/benchmark/visualization/annotation. |
| `annotations_roi14_v2/` | Nhãn frame và source metadata hiện hành; `annotations/` là bộ annotation khác cần giữ riêng. |
| `output/phase1_preprocessing/`, `output/phase1_preprocessing_new_data/`, `output/phase1_roi_metadata_v1/`, `output/phase1_roi_metadata_v2/` | Lịch sử phát triển ROI, report và JSONL; v2 là nguồn hình học được tái sử dụng. |
| `output/coordinates/`, `output/deep_learning/` | Artifact thí nghiệm sớm, không thuộc metric paired chính. |
| `output/phase2_baselines/phase2_roi14_v2/run_metadata.json`, `dataset/{manifest.jsonl,splits.json,label_roles.json,train_samples.json}`, `reports/{dataset_audit.json,metrics.json,bottle_scores.csv}` | Provenance dữ liệu, split, audit và bottle-level Phase 2. |
| `output/phase3_frame_benchmark/phase2_roi14_v2/` | Bảng Phase 3; PaDiM threshold khác protocol so sánh bốn model. |
| `output/model_benchmark/pilot_phase2_roi14_v2/{padim,patchcore,efficientad,reverse_distillation}/` | Checkpoint meta, calibration, protocol, score, coverage, failure từng model. |
| `output/model_benchmark/pilot_phase2_roi14_v2/comparison/` | Bảng paired chính: score, metric, category/video, CI, paired differences, overlap, provenance; `inspection/` hỗ trợ xem lỗi. |
| `tests/`, `README.md`, `requirements.txt`, `docs/ROI_METADATA.md` | Hợp đồng và hướng dẫn tái lập; không thay thế artifact thực nghiệm. |

**Quy tắc trích dẫn khi viết báo cáo:** luôn kèm run/study, đơn vị frame hay bottle, số video độc lập, split, threshold policy và nguồn CSV/JSON cụ thể. Không gán heatmap thành pixel-level segmentation, không coi latency model là tốc độ dây chuyền, và không nhập số từ run lịch sử vào bảng chính.
