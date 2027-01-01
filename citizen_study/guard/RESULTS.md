# S2 · Phục hồi nguồn ẩn khi thiết bị báo thấp 12 đơn vị

**Kết luận.** Bộ xác minh mới phát hiện nguồn thật trong 12/12 mô phỏng ở cả hai mô hình động lực. Khi chỉ dùng trạm công khai để ước lượng động lực, thêm bản ghi công dân giảm RMSE tại nguồn từ 21,35 xuống 8,30 và RMSE toàn lưới từ 0,955 xuống 0,799. Cảnh báo độc lập của nhánh công dân đạt recall 78,66% tại nguồn. Cái giá là nhiều báo nhầm hơn khi có nguồn thật và phải đợi thiết bị khác xác nhận. Bằng chứng ủng hộ giá trị cục bộ của dữ liệu công dân trong S2. Chưa đủ để khẳng định chống được mọi thông đồng hoặc đạt tất cả ngưỡng ban đầu.

## Từ 13,73% đến kết quả kiểm chứng độc lập

13,73% là recall trực tiếp trên lô cũ. Trên **đúng lô đó**, bản mới đạt 83,67%, phát hiện đúng 12/12 thay cho 6/12 và giảm RMSE cục bộ từ 16,43 xuống 5,95. Recall tái dựng tăng từ 13,09% lên 87,72%. Tổng báo nhầm trực tiếp của cảnh báo riêng tăng từ 37 lên 316 ô–giờ. Đây là [đối chiếu hồi cứu](historical.json).

[Lần sửa đầu](../negative/RESULTS.md) đã cải thiện recall nhưng tăng báo nhầm khi thông đồng đi kèm báo thấp. Lô đó sau đó được dùng để phát triển bước xác minh mới. Kết quả dưới đây dùng riêng 12 seed 2098434000–4011, đăng ký đầu vào tại 49dac14 và khóa thuật toán, tiêu chí tại c8c990c. Đã hoàn thành 264 trường hợp, mỗi trường hợp có hai đồng hồ và ba phương pháp ghép cặp. Có thêm 24 đối chứng AP gốc, không ghi nhận lỗi bộ giải. Không gộp các lô.

### Có nguồn thật, 20% thiết bị báo thấp

Các tỷ lệ là trung bình theo mô phỏng. Recall của cảnh báo và của trường phụ tại nguồn trùng nhau trong điều kiện này. Precision tính trên toàn lưới cho cảnh báo riêng. RMSE tính trên trường nồng độ phụ tại nguồn. Số báo nhầm là tổng ô–giờ trên toàn lưới của cảnh báo riêng.

| Động lực | Phương pháp | Recall trực tiếp | Tái dựng sau 6 giờ | RMSE trực tiếp | Precision trực tiếp | Báo nhầm |
|---|---|---:|---:|---:|---:|---:|
| Danh định | Cũ | 20,92% | 17,45% | 16,00 | 84,07% trên 7/12 | 47 |
| Danh định | Hiệu chỉnh lần đầu | 71,30% | 77,49% | 8,69 | 94,73% | 152 |
| Danh định | Xác minh mới | **79,07%** | **86,97%** | **6,92** | 88,40% | 433 |
| Ước lượng | Cũ | 21,88% | 16,24% | 18,29 | 93,76% trên 7/12 | 43 |
| Ước lượng | Hiệu chỉnh lần đầu | 72,37% | 78,24% | 10,08 | 95,44% | 145 |
| Ước lượng | Xác minh mới | **78,66%** | **85,74%** | **8,30** | 88,35% | 430 |

Hai phương pháp mới có đủ 12 mẫu precision. Mẫu không có cảnh báo được để trống. Không suy ra thay đổi precision theo cặp từ các trung bình khác mẫu. Precision trực tiếp của xác minh mới trong vùng nguồn là 99,38% và 98,73%. Khi chỉ bị −12 mà không có nguồn, cảnh báo riêng không có báo nhầm ở cả hai đồng hồ và hai nền. Đây không phải số báo nhầm của toàn trường.

**Giá trị dữ liệu công dân.** Với động lực ước lượng, nền chỉ dùng trạm không phát hiện ô vượt ngưỡng nào tại nguồn. Trường mới nhận ra 2.617/3.328 ô–giờ thật. Mức giảm RMSE tại nguồn so với nền là 13,05 đơn vị, khoảng t mô tả 95% [10,84, 15,27]. Toàn trường có 50.756 ô–giờ báo nhầm so với 50.323 của nền. Với động lực danh định, đầu ra phụ ghép trên AP giảm RMSE cục bộ từ 18,55 của AP xuống 6,92 nhưng RMSE toàn lưới 1,773 vẫn cao hơn 0,764 của nền vật lý công khai. Không suy rộng lợi ích tại nguồn thành ưu thế toàn lưới cho mọi mô hình.

**Bốn phép kiểm định chính.** So với bộ cũ trên cùng lô mới, recall trực tiếp tăng 58,15 điểm phần trăm với động lực danh định và 56,78 điểm với động lực ước lượng. Khoảng t mô tả 95% lần lượt [41,16, 75,14] và [40,02, 73,54] điểm. RMSE giảm tương ứng 9,07 và 9,99 đơn vị. Hai kiểm định dấu một phía trên nền danh định có 12/12 cặp tốt hơn, p = 0,000244. Hai kiểm định còn lại có 11/12 cặp tốt hơn, p = 0,00317. Cả bốn đạt điều kiện đồng thời. Các khoảng không điều chỉnh đa so sánh.

**So với dữ liệu sạch.** Recall trực tiếp khi sạch đạt 77,77% và 76,65% trên cùng lô. Chênh lệch −12 trừ sạch là +1,30 và +2,01 điểm, khoảng t 95% [−10,73, 13,34] và [−6,51, 10,54]. Đây là đối chiếu mô tả sau phân tích, chưa chứng minh tương đương hay không thua kém. Phương pháp mới không làm thay đổi bất kỳ đầu ra sạch nào.

## Thông đồng và độ trễ

288/288 đối chứng ngoài sai lệch âm giữ nguyên trường hiệu chỉnh theo từng phần tử, gồm thông đồng đơn lẻ, thông đồng kèm +12, sạch, +12 và +20. Trên lô mới, thông đồng đơn lẻ vẫn gây 124 ô–giờ báo nhầm trực tiếp với động lực danh định và 90 với động lực ước lượng. 384 đối chiếu ở [lô lịch sử](../negative/preservation.json) không kích hoạt nhánh mới, nên kết quả 128 ô–giờ trước đây được giữ nguyên trong phạm vi lô đó.

Bảng sau ghi số ô–giờ cảnh báo nhầm khi có cả thông đồng và báo thấp, theo thứ tự cũ → mới. Hai nhóm có thể chứa tổng cộng hơn 20% số thiết bị.

| Thời điểm bắt đầu báo thấp | Danh định trực tiếp | Ước lượng trực tiếp | Danh định tái dựng | Ước lượng tái dựng |
|---|---:|---:|---:|---:|
| Trước thông đồng 6 giờ | 81 → 0 | 45 → 15 | 43 → 15 | **19 → 22** |
| Cùng lúc | 72 → 0 | 62 → 15 | 61 → 0 | 40 → 6 |
| Sau thông đồng 6 giờ | 104 → 31 | 70 → 25 | 68 → 3 | 30 → 2 |

Không tăng báo nhầm trong 11/12 điều kiện ghép. Trường hợp còn lại tăng ba ô–giờ. Các phép so sánh này mang tính mô tả. Trễ trực tiếp từ lúc phát là 7,25 và 7,33 giờ, tính từ lần vượt ngưỡng thật là 4,17 và 4,25 giờ. Nguồn vượt ngưỡng trung bình sau 3,08 giờ nên mục tiêu phát hiện đúng trong 3 giờ kể từ lúc phát không khả thi trên lô này theo định nghĩa đã chọn.

**Điểm còn yếu.** Trong 288 giờ có nguồn trên 12 mô phỏng với động lực ước lượng, 195 giờ có đề xuất được chấp nhận, 39 giờ không có đề xuất và 48 giờ đã có đề xuất nhưng thiếu thiết bị xác nhận mới. Sáu giờ còn lại bị chặn bởi các kiểm tra khác. Đây là phân loại tuần tự theo giờ, không phải phân rã số ô vượt ngưỡng bị bỏ sót. Giới hạn hiện nay chủ yếu nằm ở bằng chứng đến kịp thời. Không bỏ điều kiện xác minh để tăng recall. Các mốc 85% trực tiếp, 90% tái dựng, 1,5 giờ sau vượt ngưỡng và điều kiện không tăng báo nhầm trong mọi tình huống ghép chưa đạt đồng thời.

## Phạm vi bảo đảm

Bộ xác minh ước lượng độ lệch âm trên nhiều vùng, đánh giá từng thiết bị dưới cả hai giả thuyết và yêu cầu có thiết bị bổ sung chưa xuất hiện trong tập quan sát tại thời điểm phát hiện lệch. Thiết bị mới có thể vẫn thuộc nhóm thông đồng. Định nghĩa hỗ trợ bên ngoài đã mở rộng, còn ngưỡng điểm và cận thay một định danh giữ nguyên khi cố định đề xuất, phân nhóm và điểm của các thiết bị khác. AP gốc giữ bán kính 8 và đường kính 16. Trường phụ nội bộ ghép AP có đường kính tối đa 52, nhánh trên nền trạm cố định tối đa 36. Không gán bảo đảm DP của nhánh công bố cho đầu ra này. Không thay bộ giải gốc, DTN, phân bổ, DP hoặc kiểm toán.

[Thiết kế](design.json) · [Phương pháp và tái tạo](METHODS.md) · [Từng mô phỏng](results/worlds.csv) · [Tổng hợp](results/summary.csv) · [Kiểm định và các ngưỡng](results/primary.json) · [Chẩn đoán](descriptive.json) · [Kiểm tra quyết định](../guard_audit.py) · [Kiểm tra điểm](../guard_score_audit.py)
