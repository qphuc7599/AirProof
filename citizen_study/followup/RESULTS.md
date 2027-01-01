# S2 và S15 · Kiểm chứng bộ lọc xác nhận quanh nguồn

**Phát hiện khi kiểm tra mã.** Trong nhánh nghiêm ngặt của [mã đã đăng ký](../followup_field.py), một người chỉ được tính là mới đến nếu lần xuất hiện đầu tiên trong tập cục bộ muộn hơn thời điểm khởi phát ước lượng. Mã đồng thời yêu cầu người ấy đã xuất hiện trước thời điểm đó trong chính tập này. Hai điều kiện loại trừ nhau. Vì vậy, kết quả bên dưới đo xác nhận bằng các ô lân cận bên ngoài nguồn. Không dùng các số này làm bằng chứng về hiệu quả của người mới đến. [Kiểm chứng bản sửa trên 12 world khác](../entrant/RESULTS.md) giữ nguyên toàn bộ ngưỡng.

## Thiết kế

Đăng ký seed ở 26ec869 và mã chấm ở 7fd542c. 12 world từ 2098432600 đến 2098432611, 16 kịch bản, hai đồng hồ, mỗi world chấm 638.976 ô–giờ. Không dùng ô–giờ làm đơn vị độc lập. Mỗi world có một lịch vận chuyển và chọn bằng chứng. Giá trị được thay đổi trước khi cắt tại cảm biến trong mô phỏng lại. Chỉ dữ liệu danh định có biên nhận. Xem [thiết kế](design.json), [phương pháp và giới hạn](METHODS.md), [kết quả chính](results/primary.json), [theo world](results/worlds.csv), [tổng hợp](results/summary.csv), [hiệu ghép cặp](results/contrasts.csv) và [mã kiểm tra](../source_crosscheck.py).

Trên sáu world phát triển đã xem trước đó, [hai cấu hình đầu](development.json) và [hai cấu hình nghiêm ngặt](development_strict.json) đạt các kết quả sau ở bước cuối. Các cột báo nhầm tính trên toàn lưới. Chọn 9/4/1 trong hai cấu hình nghiêm ngặt trước khi chấm. Các thông số này được giữ nguyên khi sửa lỗi.

| Quét / chéo / ngoài | Điều kiện nghiêm ngặt | Recall 4 × 4 | Trễ từ lúc phát | Recall 3 × 3 | Thông đồng | +20 | +12 không nguồn |
|---|---|---:|---:|---:|---:|---:|---:|
| 10/8/4 | Không | 76,08% | 6,83 giờ | 9,62% | 223 | 66 | 25 |
| 12/5/3 | Không | 77,78% | 6,50 giờ | 12,39% | 285 | 97 | 27 |
| 9/4/1 | Có | 55,35% | 12,00 giờ | 10,27% | 76 | 18 | 2 |
| 12/5/3 | Có | 50,92% | 12,17 giờ | 7,94% | 53 | 18 | 2 |

## Kiểm chứng trên 12 world độc lập với phát triển

Nguồn chính 4 × 4 phát 24 giờ từ giờ 336. Cột trễ tính từ lúc phát đến cảnh báo đúng đầu tiên. Cột 3 × 3 đo recall cảnh báo tại nguồn nhỏ. Báo nhầm là tổng ô–giờ của cảnh báo riêng trên toàn lưới. Cột tái dựng có thêm sáu giờ chờ. AP giữ nguyên, G và H là hai đối chứng từ nghiên cứu trước. Chỉ hàng cuối là ứng viên chính.

| Nhánh | Recall trực tiếp 4 × 4 | Tái dựng | Trễ (giờ) | Recall 3 × 3 | Thông đồng | +20 | +12 không nguồn |
|---|---:|---:|---:|---:|---:|---:|---:|
| AP | 0% | 0% | Không phát hiện | — | — | — | — |
| G | 86,29% | 90,47% | 6,58 | 16,24% | 1.696 | 5.074 | 171 |
| H | 77,05% | 88,66% | 7,92 | 2,92% | 629 | 293 | 0 |
| Quét theo thời gian | 77,39% | 84,84% | 6,08 | 26,18% | 729 | 326 | 239 |
| Xử lý bão hòa | 78,35% | 86,46% | 6,08 | 26,12% | 739 | 419 | 292 |
| Đa kích thước | 82,13% | 89,41% | 5,75 | 25,97% | 728 | 412 | 236 |
| Xác minh lân cận | 79,53% | 87,06% | 6,75 | 25,97% | 467 | 183 | 63 |
| Biên an toàn, điều kiện cũ | 57,54% | 67,33% | 12,00 | 16,27% | 191 | 0 | 0 |

**Không đạt đồng thời ba kiểm định chính.** So với H, recall trường sạch giảm 19,52 điểm phần trăm, khoảng t 95% [−30,83, −8,21], p một phía cho cải thiện = 0,99976. Recall cảnh báo nguồn nhỏ tăng 13,35 điểm [2,10, 24,61], p = 0,00781 với 7 cặp tốt hơn và 5 hòa. Báo nhầm do thông đồng giảm 69,63%, 8 cặp tốt hơn, 1 xấu hơn, 3 hòa, p = 0,01953. Mức giảm trung bình 36,5 ô–giờ mỗi world có khoảng t [−13,30, 86,30]. Kiểm định dấu đánh giá chiều thay đổi. Các khoảng t mô tả chưa điều chỉnh đa so sánh.

So với AP, RMSE cục bộ sạch giảm từ 18,660 xuống 11,028. Precision tại vùng phát là 99,52% nhưng trên toàn lưới chỉ đạt 73,80%. Từ lần vượt ngưỡng đầu tiên đến lần phát hiện đúng trung bình 9,17 giờ. Khi có nguồn và sai lệch +12, precision toàn lưới đạt 74,05% so với 74,72% của H. Khi không có nguồn bổ sung, cả ba chế độ sạch, +12 và −12 đều không có cảnh báo mới. Precision khi đó không xác định. Các kiểm tra tài nguyên, đối chiếu AP và hội tụ đều đạt.

Với nguồn 3 × 3, cảnh báo bắt được 181/1.038 ô–giờ vượt ngưỡng, trong đó 171 ô–giờ chưa được nền vật lý nhận diện. Với nguồn 2 × 2 chưa dùng để phát triển, recall trung bình là 40,10% trên 9 world có sự kiện. Với nguồn ngắt quãng, recall là 12,40% trên 6 world có sự kiện. Khi phải ước lượng động lực từ 48 giờ đầu và trạm công khai, recall cảnh báo 4 × 4 chỉ còn 8,03%. Không suy rộng lợi ích khi biết đúng động lực sang điều kiện ước lượng.

**Quyết định.** Giữ nguyên bằng chứng S1–S3 và các ngưỡng ban đầu. Nhánh bổ sung chưa đủ điều kiện thay thế H hay AP. Đầu ra nội bộ không đi vào phát hành DP. Không dùng kết quả thuận lợi của một bước trung gian để thay kết luận đã đăng ký.
