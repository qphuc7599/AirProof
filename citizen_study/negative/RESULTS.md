# S2 · Hiệu chỉnh theo thiết bị khi bị báo thấp

Lô thứ nhất cho thấy có thể phục hồi một phần tín hiệu nguồn ẩn, đồng thời phát hiện một bất lợi khi thông đồng và báo thấp xảy ra cùng lúc. Xem [kiểm chứng tiếp theo](../guard/RESULTS.md) cho thuật toán có thêm xác minh. Hai lô độc lập ở thời điểm đánh giá từng thuật toán. Lô thứ nhất sau đó được dùng để phát triển bước xác minh, nên không gộp chúng.

## Đối chiếu đúng lô từng cho 13,73%

Khi giữ nguyên lựa chọn bản ghi và đầu ra AP đã lưu, recall trực tiếp của cảnh báo tại nguồn tăng từ 13,73% lên 83,13%. Số mô phỏng phát hiện đúng tăng từ 6/12 lên 12/12. RMSE cục bộ giảm từ 16,43 xuống 6,38. Số ô–giờ báo nhầm toàn lưới tăng từ 37 lên 127 khi có nguồn thật. Recall tái dựng tăng từ 13,09% lên 84,83%. Đây là [phân tích hồi cứu](historical.json).

## Kiểm chứng trên 12 mô phỏng mới

Đăng ký đầu vào tại dbc12aa và khóa thuật toán tại c0fd1d4. Lô 2098433600–3611 có 264 trường hợp ghép cặp, 24 đối chứng AP và hai đồng hồ. Các giá trị là trung bình theo mô phỏng. Các số báo nhầm là tổng ô–giờ của cảnh báo riêng. Với −12 có nguồn, recall cảnh báo tại nguồn và recall trường nồng độ phụ trùng nhau trên lô này.

| Động lực | Phương pháp | Recall trực tiếp | Sau 6 giờ | RMSE cục bộ trực tiếp | Báo nhầm trực tiếp |
|---|---|---:|---:|---:|---:|
| Danh định | Bộ xác nhận cũ | 31,49% | 31,21% | 14,94 | 68 |
| Danh định | Hiệu chỉnh theo thiết bị | 71,38% | 76,86% | 8,91 | 181 |
| Ước lượng | Bộ xác nhận cũ | 28,04% | 24,45% | 17,69 | 69 |
| Ước lượng | Hiệu chỉnh theo thiết bị | 66,08% | 71,79% | 11,56 | 149 |

Cả bốn kiểm định dấu một phía đều đạt. Recall trực tiếp tăng 39,88 và 38,04 điểm phần trăm, mỗi điều kiện có 11 cặp tăng và một cặp hòa, p = 0,000488. RMSE giảm trên 12/12 cặp ở mỗi nền, p = 0,000244. Khi phải ước lượng động lực, nền công khai có RMSE 21,37. Precision cảnh báo trực tiếp toàn lưới của phương pháp hiệu chỉnh đạt 93,54% và 94,40% trên đủ 12 mô phỏng. Không phát sinh cảnh báo giả khi chỉ bị −12 và không có nguồn. Trễ sau lần vượt ngưỡng thật lần lượt là 5,17 và 5,75 giờ. Chưa đạt mục tiêu recall và độ trễ.

Các điều kiện không có sai lệch âm giữ nguyên 288/288 đầu ra đối chứng. Khi thông đồng đi kèm −12, báo nhầm trực tiếp tăng từ 115 lên 159 với nền danh định và từ 104 lên 179 với nền ước lượng. Vì vậy bước hiệu chỉnh riêng chưa đủ để thay thế bộ xác nhận. Giữ nguyên mọi kết quả bất lợi, gồm các thử nghiệm −8 và −16 trong bảng tổng hợp.

[Phương pháp](METHODS.md) · [Kiểm định](results/primary.json) · [Từng mô phỏng](results/worlds.csv) · [Tổng hợp](results/summary.csv) · [Đối chiếu dữ liệu cũ](preservation.json)
