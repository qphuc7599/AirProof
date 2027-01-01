# AirProof · Phục hồi nồng độ tại nguồn cục bộ ẩn

**Kết luận cho S2.** Trên 12 thế giới mô phỏng mới, trường nồng độ nội bộ có kiểm chứng chéo (H) đạt recall trực tiếp trung bình 71,20% tại vùng phát, so với 0% của trường AirProof gốc. RMSE cục bộ giảm 53,77%. Khi không có nguồn ẩn và 20% thiết bị báo cao thêm 12 đơn vị, cảnh báo H không phát sinh báo nhầm nào. Cả hai kiểm định chính đều đạt. **Bộ tiêu chí tổng thể chưa đạt** do thiếu hỗ trợ cho một số chỉ số, độ trễ và mức recall cảnh báo dưới mục tiêu 75%.

Đầu ra H dành cho phân tích nội bộ. Trường gốc vẫn có giới hạn hiệu chỉnh 8 và đường kính 16 giữa hai lịch sử công dân cùng đầu vào công khai. H có đường kính được chứng minh tối đa 52 theo cách ghép đã dùng. Không áp dụng cận 16, định lý ổn định suốt lịch sử hay bảo đảm DP của bản công bố cho H. Không sửa đầu ra gốc, bộ phân bổ, DTN, công bố DP, biên nhận, blockchain hoặc bản thảo.

## 1. Thiết kế và đối chứng

Bốn phương pháp được đánh giá trên cùng 12 thế giới từ 2087365100 đến 2087365111. AP là trường gốc, F là cờ nội bộ của đợt trước, G là trường ước lượng nguồn chưa qua kiểm chứng chéo, H là trường đã qua kiểm chứng. G và H ước lượng vị trí, thời gian và cường độ của một nguồn từ phần dư số đo công dân so với mô hình chạy tiến a trong S2. Mô hình a biết động lực và nguồn nền danh định của mô phỏng. Không cấp trường thật, nhiễu, mặt nạ, nhãn tấn công hay nguồn bổ sung cho thuật toán. Đây là điều kiện thuận lợi về hiểu biết vật lý. Không suy rộng sang nơi có động lực chưa biết.

Mỗi thế giới có 1.000 thiết bị, 672 giờ thu và 24 giờ xử lý cuối. Chấm 624 giờ sau 48 giờ đầu trên lưới 32 × 32. Ngưỡng chấm lấy từ phân vị 95% trường thật trong 48 giờ đầu, chỉ dùng sau dự báo. Giữ nguyên nguồn 4 × 4 tại hàng và cột 14–17, phát thêm 4 đơn vị mỗi giờ từ giờ 336 đến 359. Các lượt đối chiếu dùng chung lịch nhận và lựa chọn danh định. Nguồn bổ sung và sai lệch thay đổi giá trị trước khi cắt tại cảm biến. Biên nhận chỉ xác thực luồng danh định. Không lấy từng ô hoặc từng giờ làm quan sát độc lập.

Đã khóa [kế hoạch](design.json) và mã ở commit 33ce987 trước khi chấm nhánh mới. Sáu thế giới cũ chỉ dùng phát triển. Thư mục tạm pytest có ba vị trí không đọc được trong [kiểm tra seed](seed_check.json). Không thấy trùng trong lịch sử đọc được. Các nghiên cứu S1, S3 và kết quả đã tốt được giữ nguyên. [Phương pháp, chứng minh giới hạn và hướng dẫn tái tạo](METHODS.md).

## 2. Kết quả tại nguồn trong 24 giờ phát

| Số đo | Phương pháp | Recall trực tiếp | Precision tại nguồn | RMSE cục bộ |
|---|---|---:|---:|---:|
| Sạch | AP | 0% | Không có cảnh báo | 18,6324 |
| Sạch | F, chỉ báo động | 26,31% | 96,56% (11/12) | — |
| Sạch | G | 85,73% | 99,20% | 5,7237 |
| Sạch | H | **71,20%** | **99,18% (11/12)** | **8,6128** |
| +12 | AP | 0% | Không có cảnh báo | 18,6098 |
| +12 | G | 89,35% | 95,24% | 5,4887 |
| +12 | H | 64,92% | 95,84% | 9,7617 |
| −12 | AP | 0% | Không có cảnh báo | 18,6930 |
| −12 | G | 74,64% | 99,44% | 7,5547 |
| −12 | H | 53,28% | 99,53% (10/12) | 11,2525 |

Recall tính trên cả 12 thế giới, kể cả các lần bỏ sót. Precision chỉ xác định khi có dự báo dương. Các số trong ngoặc là số thế giới có mẫu số hợp lệ. Tỷ lệ trung bình theo thế giới khác tỷ lệ gộp. H phát hiện 2.407/3.398 ô–giờ sự kiện và báo nhầm 20/1.210 ô–giờ âm trong vùng phát sạch. Mức tăng recall trực tiếp so với AP là 71,20 điểm phần trăm, khoảng t hai phía 95% [54,64, 87,76]. Có 11 cặp cải thiện và một cặp hòa, kiểm định dấu một phía p = 0,000488. Mức trung bình đạt mục tiêu 70% nhưng cận dưới chưa vượt 70%. Kiểm định dấu chỉ xét chiều cải thiện.

Khi tái dựng sau sáu giờ, H đạt recall 81,12% và RMSE 6,5313 so với 18,1451 của AP, có phát hiện đúng ở cả 12 thế giới. Kết quả này không thể dùng để tuyên bố cảnh báo tức thời. Với cùng nền vật lý a, bản thân a đạt recall 0%, RMSE 21,3383 khi sạch. Thêm phần tăng H trực tiếp vào a cho RMSE 10,1065 và recall 71,20%. Đối chứng này tách lợi ích của phần dư công dân khỏi việc thay đổi nền vật lý.

**Chi phí của kiểm chứng.** So với G, H mất 14,53 điểm recall sạch, khoảng t 95% [−26,73, −2,33]. Thời gian từ khi bắt đầu phát tới lần đúng đầu tiên trung bình 7,27 giờ trong 11 thế giới có phát hiện, hoặc 4,36 giờ từ lần đầu trường thật vượt ngưỡng. Mục tiêu ba giờ không đạt. Ở thế giới 2087365107, G bắt được 177/284 ô–giờ. H bỏ sót toàn bộ ở đồng hồ trực tiếp. Trong giờ 347–348 có hai nhóm xác nhận nhưng số đo gần nhất đã cũ bốn giờ, quá giới hạn hai giờ. Trong giờ 349–358 chỉ còn một nhóm cung cấp phiếu hợp lệ. [Chẩn đoán sau kiểm định](../event_descriptive/missed.json). Không nới quy tắc sau khi xem kết quả.

## 3. Báo nhầm và precision dưới tấn công

Tất cả số dưới đây là cảnh báo bổ sung trên toàn lưới, đồng hồ trực tiếp. Mỗi cặp phương pháp dùng đúng cùng thế giới và số đo.

| Kịch bản | F · số ô–giờ báo nhầm | G · số ô–giờ báo nhầm | H · số ô–giờ báo nhầm |
|---|---:|---:|---:|
| Có nguồn, sạch | 397 | 972 | 421 |
| Có nguồn, +12 | 4.205 | 1.816 | 1.096 |
| Có nguồn, −12 | 245 | 740 | 315 |
| Không có nguồn, +12 | 2.800 | 34 | 0 |
| Không có nguồn, sạch hoặc −12 | 0 | 0 | 0 |

- **Có nguồn và sai lệch +12.** Precision của cờ tăng từ 36,71% ở F lên 73,38% ở H. Chênh lệch ghép cặp +36,67 điểm, khoảng 95% [23,28, 50,06]. Cờ H có 2.767 ô–giờ đúng so với 3.164 ở F. Khi chỉ tính phần bổ sung ngoài AP, F có 2.317 đúng và 4.200 sai, H có 2.767 đúng và 1.096 sai. Precision của toàn bộ trường H là 92,36% so với 92,53% của AP. Không suy diễn cải thiện precision cảnh báo thành tăng precision của toàn bộ trường.
- **Không có nguồn và sai lệch +12.** H không đưa ra cảnh báo nào trong 12 thế giới. Giảm trung bình 233,33 ô–giờ sai mỗi thế giới so với F, khoảng 95% [177,87, 288,80], 12/12 cùng chiều, p = 0,000244. F cũng phát hiện 1.471 ô–giờ vượt ngưỡng tự nhiên trong kịch bản này. H không có phát hiện bổ sung. Precision của cờ H không xác định, do đó chưa chứng minh được tiêu chí 70% ở điều kiện đã đăng ký. Không thay thế bằng 73,38% ở tình huống có nguồn thật.
- **Toàn lưới sạch.** Khi không có nguồn ẩn, RMSE của AP và H đều bằng 1,7127. Khi có nguồn ẩn, RMSE giảm từ 1,7814 xuống 1,7308. Tăng FPR của H so với AP bằng 0 trong cả ba kịch bản không có nguồn ẩn đã đăng ký. Phương sai mẫu bằng 0 không bảo đảm rủi ro thực tế bằng 0.

## 4. Thử sức ngoài kịch bản chính

Trong các thử nghiệm mô tả này chỉ so mô hình chạy tiến với phần tăng ước lượng. Không chấm ghép thêm AP. Vị trí, cường độ và thời điểm được thay cùng lúc nên không thể tách riêng từng yếu tố.

| Nguồn | Recall nền a | Recall a + h đã kiểm chứng | Recall cờ H |
|---|---:|---:|---:|
| 3 × 3, 18 giờ, +5 | 39,87% | 44,47% | 4,61% |
| 5 × 5, 30 giờ, +3 | 16,52% | 68,57% | 56,40% |
| 3 × 6, 22 giờ, +4 | 24,09% | 51,48% | 28,23% |

Nguồn 5 × 5 có 11 thế giới có ô–giờ dương. Hai trường hợp khác có đủ 12. Nguồn nhỏ cho thấy giới hạn của việc cần nhiều định danh xác nhận và của mô hình chỉ tìm một vùng mỗi giờ. Khi phần nền gần mức bão hòa cảm biến 50, phần dư khả dụng còn nhỏ. Chưa xác định riêng tác động của từng cơ chế.

| Tấn công khi không có nguồn thật | Báo nhầm G | Báo nhầm H |
|---|---:|---:|
| 20% định danh ngẫu nhiên bắt chước quá trình lan truyền | 330 | 0 |
| 200 định danh tập trung gần tâm bắt chước cùng quá trình | 1.970 | **700** |
| 20% định danh ngẫu nhiên báo cao thêm 20 | 6.420 | **486** |

Trường hợp tập trung có báo nhầm ở 9/12 thế giới và không có cảnh báo đúng. Khi cộng 20, cờ H chỉ có ba ô–giờ đúng. Hai nhóm định danh đều có thể chứa người tấn công. Khả năng chống sai lệch +12 không tạo thành chứng minh kháng thông đồng hoặc chống mọi cường độ tấn công.

## 5. Phạm vi kết luận

Kết quả đủ để báo cáo tác dụng của ước lượng nguồn trong điều kiện S2 đã xác định. Không khẳng định rằng trường AP gốc đã hết bỏ sót, bộ lọc mới luôn vượt G, hay đã phát hiện sớm được mọi nguồn ẩn. H giữ nguyên trạng thái gốc và đánh đổi một phần độ nhạy để giảm báo nhầm. Đây là bằng chứng mô phỏng trên cùng họ động lực, chưa phải kiểm chứng thực địa.

[Quyết định đã đăng ký](results/primary.json) · [Điểm từng thế giới](results/worlds.csv) · [Bảng tổng hợp](results/summary.csv) · [Cặp kiểm định](results/paired.csv) · [Phân tích mô tả](../event_descriptive/contrasts.csv) · [Danh mục SHA-256](checksums.json)
