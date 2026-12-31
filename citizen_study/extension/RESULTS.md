# AirProof · Kiểm chứng nguồn cục bộ ẩn và đối chứng vật lý cập nhật theo trạm

**Phát hiện được một phần nguồn cục bộ ẩn bằng cảnh báo nội bộ.** Khi số đo sạch, tín hiệu mới phát hiện đúng ít nhất một lần trong cả 12 thế giới xác nhận. Recall trung bình trong vùng và thời gian phát nguồn đạt 34,47%. Trường nồng độ của AirProof vẫn có recall 0% ở đó. Hai kết quả trả lời hai câu hỏi khác nhau.

**Giá trị của số đo công dân phụ thuộc vào đối chứng.** Sau khi thêm cập nhật trạm vào mô hình vật lý, số đo công dân giảm RMSE tái dựng 7,91–12,57% khi biên độ nguồn sai ±25% hoặc ±50% và giữ nguyên bộ giải. Lợi ích này không đồng đều ở ±10% và đảo chiều khi mô hình vật lý chính xác.

## 1. Vì sao trường nồng độ bỏ sót nguồn ẩn?

Mô phỏng thêm 4 đơn vị mỗi giờ tại 16 ô trung tâm (hàng và cột 14–17) trong các giờ 336–359, sau đó tác động lan truyền theo động lực của trường. Các nhánh dự báo và cảnh báo không được biết vị trí, thời điểm hoặc cường độ nguồn này. Ngưỡng chấm là phân vị 95% của trường thật trong 48 giờ đầu, chỉ đánh giá sau khi có đầu ra.

Trên 12 thế giới xác nhận, vùng phát có 4.608 ô–giờ, trong đó 3.110 ô–giờ vượt hoặc bằng ngưỡng. Tại 3.086/3.110 ô–giờ đã có ít nhất ba người cung cấp số đo trong lân cận và cửa sổ xét. Tuy nhiên, chỉ 155/3.110 ô–giờ có trần m + 8 đủ cao để chạm ngưỡng. Với 2.955 ô–giờ còn lại, ngay cả hiệu chỉnh dương lớn nhất mà hợp đồng cho phép cũng không thể phát hiện. Tại 155 ô–giờ còn khả năng, bộ giải thực tế không vượt ngưỡng lần nào. Thiếu dữ liệu đơn thuần không giải thích hết kết quả.

Cảnh báo đọc các bản ghi đã chọn, dùng số đo gần nhất của từng định danh trong sáu giờ và bán kính hai ô. Cần ít nhất ba người có phần dư lớn hơn 8, chiếm đa số tuyệt đối, trải trên ít nhất hai ô và có một người ở bán kính một ô. Quy tắc xác nhận còn đòi hỏi ít nhất hai người có phần dư lớn hơn 15,3017 (làm tròn). Quy tắc quét toàn lưới. Đồng hồ trực tiếp chỉ dùng số đo đã được chọn khi xuất kết quả. Đồng hồ tái dựng cho phép nhận trễ sáu giờ với thời điểm thu không vượt giờ đích.

Cảnh báo chỉ trả về một cờ nội bộ. Không đưa cờ vào ước lượng, phân bổ, DTN, kênh công bố hay sổ kiểm toán. Với cùng đầu vào công khai, mỗi trường vẫn nằm trong biên ±8 quanh tâm nên hai lịch sử bất kỳ chênh tối đa 16 tại mỗi ô. Bảo đảm DP áp dụng cho bản công bố đã bảo vệ. Cờ nội bộ không được công bố theo bảo đảm đó. [Lập luận, giả định và giới hạn](METHODS.md)

## 2. Kiểm chứng trên hai mẫu tách biệt

Mỗi mẫu có 12 thế giới, mỗi thế giới có và không có nguồn ẩn, trong ba chế độ sạch, sai lệch −12 và +12 trên cùng 20% định danh từ giờ 336. Mỗi thế giới mô phỏng 1.000 thiết bị, 672 giờ thu, 24 giờ xử lý cuối và 638.976 ô–giờ được chấm. Mỗi luồng danh định được vận chuyển một lần. Sáu kịch bản dùng chung lịch và tập được chọn, thay đổi giá trị trước khi cắt ngưỡng cảm biến. Biên nhận đã ký chỉ thuộc luồng danh định. Đây là kiểm chứng mô phỏng với hạt giống mới, cùng hình học nguồn và cùng cơ chế tạo dữ liệu.

- [Lần đầu](design.json), seed 2146312010–2146312021. Recall tăng 43,19 điểm phần trăm nhưng mức tăng báo nhầm khi không có nguồn ẩn và bị cộng 12 đạt 0,4950 điểm, cận trên một phía 0,5458 điểm. **Không đạt** trần 0,20 điểm. [Kết quả giữ nguyên](hidden/primary.json)
- [Lần xác nhận](confirmation/design.json), seed 2146513030–2146513041. Sau thất bại trên, bổ sung duy nhất điều kiện hai phiếu mạnh và đăng ký trước khi tính điểm ở commit df1b99c. Không đổi ngưỡng đánh giá, không gộp hai mẫu, không chỉnh tiếp. [Kết quả xác nhận](confirmation/hidden/primary.json)

So sánh chính dùng phép hợp logic giữa cờ và kết quả vượt ngưỡng của trường, so với chỉ xét trường. Đơn vị suy luận là hiệu ghép cặp theo thế giới. Kết quả trực tiếp ở mẫu xác nhận như sau.

| Tiêu chí đăng ký | Quan sát | Kết luận |
|---|---:|---|
| Tăng recall tại nguồn khi sạch ≥20 điểm phần trăm | +34,47 điểm, khoảng t hai phía 95% [23,71, 45,23] | Đạt |
| Cận dưới t một phía 95% >0 và kiểm định dấu một phía p <0,05 | +25,69 điểm, 12/12 tăng, p = 0,000244 | Đạt |
| Cận trên t một phía 95% của mức tăng tỷ lệ báo nhầm toàn lưới dưới 0,20 điểm khi không có nguồn ẩn | Sạch 0, sai lệch âm 0, sai lệch dương 0,05746 điểm | Đạt |
| Đủ cặp, không có lỗi hội tụ ở các lượt bắt buộc | 72/72 lượt, không ghi nhận lỗi | Đạt |

Tỷ lệ được tính từng thế giới rồi lấy trung bình. Khi sạch, cảnh báo nhận diện 1.060/3.110 ô–giờ sự kiện, báo nhầm 48/1.498 ô–giờ âm trong vùng hoạt động. Tỷ lệ gộp khác trung bình theo thế giới. Precision tại đó trung bình 96,48%, tỷ lệ báo nhầm 3,06%, thời gian từ lúc bắt đầu phát đến lần đúng đầu tiên 8,25 giờ. Recall tái dựng đạt 35,68%. Recall trực tiếp tại nguồn khi bị trừ 12 là 27,70% và khi bị cộng 12 là 50,05%. Sai lệch dương tự làm tăng số lần kích hoạt.

**Chi phí cảnh báo.** Trên toàn lưới sạch có nguồn ẩn, recall của trường tăng từ 71,74% lên 71,96% khi kết hợp cờ. Precision riêng của cờ trên toàn lưới đạt 80,63%. Khi không có nguồn ẩn và bị cộng 12, tỷ lệ báo nhầm toàn lưới tăng từ 0,43651% lên 0,48456%, tăng 0,04806 điểm theo số chưa làm tròn. Riêng cờ có 3.412 ô–giờ báo nhầm, trung bình 284,33 mỗi thế giới, precision trung bình 8,54%. Có trung bình 83,42 giờ xuất hiện cờ đúng hoặc sai. Không có nguồn ẩn vẫn có thể có các vượt ngưỡng tự nhiên. Các cận bằng 0 ở hai chế độ còn lại phản ánh mẫu có phương sai quan sát bằng 0. Không bảo đảm rủi ro bằng 0 ở nơi khác.

So trên **cùng mẫu xác nhận**, hai phiếu mạnh làm giảm số ô–giờ báo nhầm trung bình của cờ từ 2.881,08 xuống 284,33 khi không có nguồn ẩn và bị cộng 12. Đổi lại, recall tại nguồn khi sạch giảm từ 36,59% xuống 34,47%. Đây là so sánh mô tả. Không thể dùng chênh lệch 43,19% và 34,47% giữa hai mẫu để đo riêng tác động của việc sửa quy tắc.

[Điểm từng thế giới](confirmation/hidden/worlds.csv) · [Tổng hợp theo phạm vi](confirmation/hidden/summary.csv) · [Hiệu ghép cặp](confirmation/hidden/paired.csv) · [So sánh hai quy tắc](confirmation/rule_contrasts.csv)

## 3. Sai lệch hai chiều và cập nhật từ 16 trạm

Giữ 12 thế giới lịch sử của S1–S2. Tái sử dụng 72 tổ hợp điều kiện và thế giới đã có cho các nhánh gốc, bổ sung 36 tổ hợp sai lệch dương và tính đối chứng mới trên đủ 108 tổ hợp. Chỉ nhân hệ số thành phần nguồn dạng luồng, giữ nền và trường thật cố định giữa các mức sai lệch. Trường hợp ước lượng chỉ khớp động lực từ 48 giờ đầu. Khi biết chính xác vật lý, nhánh chạy tiến vẫn có thông tin đặc quyền của trình mô phỏng.

Các nhánh a–d theo [nghiên cứu gốc](../RESULTS.md). a chạy tiến, b và c dùng bộ giải AirProof với bản đồ trạm khi tắt và bật số đo công dân, d dùng a làm tâm. Nhánh e hiệu chỉnh dự báo vật lý bằng sai số tại 16 trạm cùng giờ, nội suy xuyên tâm với hệ số cập nhật 0,25. Nhánh f và g dùng e làm tâm, cùng bộ giải, lần lượt tắt và bật dữ liệu công dân. Các nhánh e–g được đánh giá trong điều kiện sạch. Bảng ghi RMSE tái dựng trung bình, thấp hơn là tốt hơn.

| Điều kiện | a | b | c | d | e | f | g |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vật lý chính xác | 0,4849 | 2,0518 | 1,8091 | 0,5365 | 0,5559 | 0,5423 | 0,5765 |
| Ước lượng | 13,3353 | 2,0806 | 1,8352 | 12,5476 | 3,6058 | 3,7012 | 3,2646 |
| −10% | 1,4344 | 2,0538 | 1,8110 | 1,2790 | 0,6653 | 0,6590 | 0,6655 |
| +10% | 1,4308 | 2,0499 | 1,8073 | 1,2583 | 0,6660 | 0,6598 | 0,6537 |
| −25% | 3,4056 | 2,0569 | 1,8140 | 2,9732 | 1,0691 | 1,0814 | 0,9959 |
| +25% | 3,4018 | 2,0472 | 1,8048 | 2,9667 | 1,0706 | 1,0830 | 0,9778 |
| −50% | 6,7569 | 2,0626 | 1,8193 | 6,1496 | 1,9088 | 1,9480 | 1,7170 |
| +50% | 6,7531 | 2,0432 | 1,8010 | 6,1461 | 1,9106 | 1,9498 | 1,7047 |
| Nguồn ẩn | 0,7647 | 2,1077 | 1,8657 | 0,7693 | 0,8116 | 0,8024 | 0,7978 |

**Hiệu riêng của dữ liệu công dân.** Với tâm cập nhật từ trạm, g−f cho thấy mức giảm RMSE tái dựng 11,80% ở động lực ước lượng, 7,91% và 9,71% ở −25% và +25%, 11,86% và 12,57% ở −50% và +50% (tỷ số các trung bình). Cả 12 cặp đều cải thiện ở từng điều kiện này. Ở −10% sai số tăng 0,98%, ở +10% giảm 0,93% và khi vật lý chính xác tăng 6,31%. Ở nguồn ẩn, hiệu −0,0046 có khoảng 95% [−0,0114, +0,0021], chỉ 6/12 cặp cải thiện. Tất cả trường a–g đều bỏ sót sự kiện trong vùng phát trên cả hai đồng hồ.

**Thay đối chứng làm thay đổi kết luận.** Nhánh c tốt hơn b trên cả chín điều kiện tái dựng. Khi so c với e, c chỉ vượt e ở ±50% trong sáu mức sai lệch. Ở ±25%, c vượt a nhưng thua e. Nhánh g vượt e khi tái dựng ở ±25% và ±50%, song thua e khi xuất trực tiếp ở cả sáu mức sai lệch. So sánh g−e gồm cả ảnh hưởng bộ giải. Không thể quy toàn bộ chênh lệch này cho số đo công dân.

Các khoảng t ghép cặp của phần vật lý là mô tả, không điều chỉnh đa so sánh. Giữ nguyên cảnh báo hội tụ lịch sử nhánh d, động lực ước lượng, seed 6251304, một trong 630 bước. Không phát sinh cảnh báo mới. [Ma trận](physics/completion.json) · [Từng thế giới](physics/worlds.csv) · [Cả hai đồng hồ](physics/summary.csv) · [Hiệu và khoảng 95%](physics/contrasts.csv)

## 4. Phạm vi đối chiếu và tái tạo

Giữ nguyên S1, S3 đã sửa đồng hồ và các kết quả lịch sử. Kiểm tra seed không thấy trùng trong phần lịch sử đọc được. Có ba thư mục tạm pytest không truy cập được, xem [lần đầu](seed_check.json) và [xác nhận](confirmation/seed_check.json). Không suy rộng sang nguồn có vị trí, kích thước, thời lượng khác, dữ liệu thực hoặc kẻ tấn công tùy ý. Chưa đo chi phí vận hành của người trực cảnh báo.

Chạy `python extension_audit.py` trong thư mục citizen_study để đối chiếu tệp đã công bố với [danh mục SHA-256](integrity.json), luồng vận chuyển, ma trận, hiệu ghép cặp, kiểm định và quyết định của hai lần thử. [Phương pháp và lệnh tái tạo từ đầu](METHODS.md) · [Kết quả S1–S3](../RESULTS.md)
