# Bộ ảnh Minh họa Luồng Quay Ngang Thân Chai

Trích xuất từ [33_BC_cap_nhat_ROI_KFold_v3.docx](../../drafts/33_BC_cap_nhat_ROI_KFold_v3.docx) phục vụ tái sử dụng cho báo cáo mới.

| Tệp ảnh | Ký hiệu trong báo cáo | Nội dung & Chú thích |
|---|---|---|
| [Hinh_3_3_quy_trinh_ROI_mat_na_14_mau_sach_TN.png](Hinh_3_3_quy_trinh_ROI_mat_na_14_mau_sach_TN.png) | Hình 3.3 | Minh họa quy trình trích xuất khung hình gốc, vùng ROI chuẩn hóa `512×256`, mặt nạ kiểm định cắt vùng đáy `14%` và bản đồ nhiệt trên mẫu chai chuẩn sạch (`TH1: bình thường/IMG_0944.MOV #115` – cả 4 mô hình nhận diện đúng mẫu sạch TN). |
| [Hinh_4_5_bieu_do_kiem_dinh_cheo_5_Fold_OOF.png](Hinh_4_5_bieu_do_kiem_dinh_cheo_5_Fold_OOF.png) | Hình 4.5 | Biểu đồ đối sánh hiệu năng kiểm định chéo 5-Fold (`32` video dị vật, `36` video kiểm thử đầy đủ, độ ổn định qua 5 Fold và độ đặc hiệu ngoại mẫu OOF trên `20/20` video chuẩn sạch độc lập) của bốn mô hình học sâu. |
| [Hinh_4_6_bang_doi_sanh_4_nhom_mau_dac_trung.png](Hinh_4_6_bang_doi_sanh_4_nhom_mau_dac_trung.png) | Hình 4.6 | Đối sánh trực quan khung hình gốc, vùng ROI `512×256`, mặt nạ kiểm định (cắt đáy `14%`) và bản đồ nhiệt của bốn mô hình học sâu trên 4 nhóm mẫu đặc trưng (`TH1`: bình thường, `TH2`: vật thể đen, `TH3`: dị vật nhỏ đỏ, `TH4`: màng nhựa trong suốt). |
| [Hinh_4_7_di_vat_sat_bien_thanh_chai_TP.png](Hinh_4_7_di_vat_sat_bien_thanh_chai_TP.png) | Hình 4.7 | Minh họa trường hợp dị vật bám sát biên mặt nạ thành chai (`TH5: thành chai/IMG_0990.MOV #105`): Reverse Distillation, PatchCore và EfficientAD định vị chính xác đỉnh dị vật sát biên (`TP`) nhờ cơ chế nội suy chuẩn hóa theo mặt nạ. |
| [Hinh_5_2_quy_dao_xoay_3D_IMG_0971_FN_vs_TP.png](Hinh_5_2_quy_dao_xoay_3D_IMG_0971_FN_vs_TP.png) | Hình 5.2 | Minh họa quỹ đạo xoáy 3 chiều trên cùng một chai lỗi (`TH6: nhỏ đỏ/IMG_0971.MOV`): tại khung hình `#106` dị vật tạm thời khuất khúc xạ thành trụ (`FN` cục bộ), và tại khung hình `#83` dị vật xoay ra vùng sáng được cả 4 mô hình phát hiện chính xác (`TP`). |
