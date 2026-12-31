# Kết quả thực nghiệm AirProof S1–S3

**Kết luận chính.** Dữ liệu công dân giảm sai số khi bộ giải dùng tham chiếu từ trạm và khí tượng. Khi đã biết chính xác phương trình chuyển trạng thái và nguồn phát của mô phỏng, dự báo chạy tiến một mình chính xác hơn cả hai cách kết hợp với dữ liệu công dân đã thử. Kết quả này giới hạn phạm vi kết luận về giá trị của dữ liệu công dân.

Cả ba nghiên cứu sử dụng mô phỏng 1.000 tác nhân, lưới 32 × 32, 672 giờ thu nhận. Chấm 638.976 ô-giờ mỗi world từ giờ 48 đến hết 671. Mỗi world có một ngưỡng sự kiện bằng phân vị 95% của trường thật trong 48 giờ đầu, chỉ dùng ở bước chấm. Sự kiện ở đây là ô-giờ đạt hoặc vượt ngưỡng. Một đợt ô nhiễm có thể tạo nhiều ô-giờ. Recall và tỷ lệ báo nhầm được tính trong từng world rồi lấy trung bình. Khoảng tin cậy (KTC) 95% dùng phân phối t trên 12 hiệu ghép cặp, không coi ô-giờ là độc lập. Các khoảng mô tả không điều chỉnh đa so sánh.

## S1. Đối chứng trên 12 world lịch sử

Đủ 12 world × 2 điều kiện × 4 nhánh × 2 đồng hồ. Nhánh a và b không nhận bản ghi công dân nên dùng chung giữa hai điều kiện. Cả 24 dự báo c được dùng lại sau khi kiểm tra SHA-256, seed, cấu hình, trace, danh sách đã chọn và điểm cũ. Mọi giờ chọn bản ghi đều từ giờ thu nhận đến tối đa 6 giờ sau. Không phát hiện sai lệch giá trị lịch sử hay lỗi hội tụ S1.

| Nhánh, điều kiện sạch | RMSE trực tiếp | RMSE tái dựng | Recall trực tiếp | Recall tái dựng |
|---|---:|---:|---:|---:|
| a. Chạy tiến biết đúng động lực và nguồn phát | 0,4849 | 0,4849 | 97,62% | 97,62% |
| b. AP tham chiếu trạm, không có bản ghi công dân | 1,9535 | 2,0518 | 67,45% | 64,44% |
| c. AP như bài | 1,7977 | 1,8091 | 71,66% | 71,22% |
| d. AP lấy a làm tham chiếu | 0,5275 | 0,5365 | 97,43% | 97,40% |

Trên 574.443 ô-giờ sự kiện ở 12 world, c nhận diện trực tiếp 411.577, b nhận diện 387.423. Chênh lệch recall trung bình theo world là +4,20 điểm phần trăm, KTC [3,84, 4,57]. RMSE trực tiếp c−b là −0,1558, KTC [−0,1673, −0,1444].

| Hiệu RMSE tái dựng | Sạch, KTC 95% | Sai lệch âm, KTC 95% | Số world tốt hơn, sạch / sai lệch âm |
|---|---:|---:|---:|
| c−b | −0,2427 [−0,2560, −0,2293] | −0,1849 [−0,1992, −0,1706] | 12 / 12 |
| c−a | +1,3243 [1,2227, 1,4258] | +1,3820 [1,2806, 1,4835] | 0 / 0 |
| d−a | +0,0516 [0,0490, 0,0542] | +0,1652 [0,1612, 0,1692] | 0 / 0 |

Với tham chiếu trạm, c giảm 11,83% RMSE tái dựng so với b. Con số 14% so với PUBLIC trong bài còn bao gồm khác biệt về thông tin động lực. PUBLIC trả trực tiếp bản đồ trạm, RMSE 2,1044. So sánh c−a thay đổi cả cách dùng dữ liệu trạm, nên hai so sánh có thể quy tác dụng cho kênh công dân là c−b và d−a.

Dự báo a khởi tạo bằng nền 12, không nhận trường thật ban đầu. Nếu chuẩn toán tử ≤ 0,9, nhiễu độc lập trung bình 0 với độ lệch chuẩn 0,35 và phép chiếu không giãn, cận căn của MSE kỳ vọng sau khi sai số ban đầu suy giảm là 0,35/√(1−0,9²) ≈ 0,803. RMSE đo được 0,4849 phù hợp cận này. Đây là cận kỳ vọng dưới động lực đúng. Cận không bắt buộc từng mẫu phải thấp hơn 0,803.

[Xem từng world](evidence/S1/worlds.csv) · [Hiệu ghép cặp](evidence/S1/paired.csv) · [Tất cả KTC](evidence/S1/contrasts.csv)

## S2. Khi mô hình vật lý sai

Đủ 5 điều kiện × 12 world × 2 chế độ số đo × 4 nhánh × 2 đồng hồ. Tái sử dụng đúng các world S1. Cột cuối là hiệu RMSE tái dựng khi thêm dữ liệu công dân vào dự báo chạy tiến trong điều kiện sạch.

| Điều kiện | a | b | c | d | d−a, KTC 95% |
|---|---:|---:|---:|---:|---:|
| Ước lượng từ 48 giờ đầu | 13,3353 | 2,0806 | 1,8352 | 12,5476 | −0,7877 [−0,8167, −0,7586] |
| Nguồn thấp hơn 10% | 1,4344 | 2,0538 | 1,8110 | 1,2790 | −0,1554 [−0,1619, −0,1489] |
| Nguồn thấp hơn 25% | 3,4056 | 2,0569 | 1,8140 | 2,9732 | −0,4323 [−0,4490, −0,4157] |
| Nguồn thấp hơn 50% | 6,7569 | 2,0626 | 1,8193 | 6,1496 | −0,6073 [−0,6213, −0,5933] |
| Nguồn cục bộ ẩn | 0,7647 | 2,1077 | 1,8657 | 0,7693 | +0,0046 [−0,0023, 0,0115] |

- Với động lực ước lượng, c−b = −0,2453 [−0,2583, −0,2324]. Nhánh a chạy tự do 624 giờ sau hiệu chuẩn nên có thể lệch rất xa. Phần lớn chênh lệch c−a trong trường hợp này đến từ khác biệt giữa các mô hình và việc cập nhật trạm. Không quy toàn bộ chênh lệch cho dữ liệu công dân.
- Khi chỉ giảm biên độ nguồn phát, d cải thiện so với a ở cả 12 world tại mỗi mức. Nhánh c vẫn kém a ở mức 10% và tốt hơn a tại 25% và 50%. Chỉ ba mức giảm được kiểm tra, chưa xác định ngưỡng chuyển tiếp liên tục hoặc tác dụng khi nguồn bị ước lượng cao. Dù d giảm RMSE ở mức 50%, recall trực tiếp của d vẫn bằng 0.
- Với số đo bị hạ 12 đơn vị trên 20% thiết bị từ giờ 336, c−b vẫn âm ở cả 12 world trong từng điều kiện. Mức giảm trung bình từ 0,1837 đến 0,1888. Dưới nguồn ẩn, d−a tăng lên +0,0914 [0,0848, 0,0981].
- Một lần giải trong 630 bước ở world 6251304, nhánh d, điều kiện ước lượng sạch, có sai số tối ưu chiếu 1,116 × 10⁻⁶ vượt dung sai 10⁻⁶. Cùng lần giải này được đánh dấu ở cả hai đồng hồ. Đã giữ dữ liệu và cờ lỗi. Không thay seed.

### Sự kiện cục bộ

Bơm thêm 4 đơn vị mỗi giờ vào 16 ô trong 24 giờ từ giờ 336, sau đó để khuếch tán theo động lực nền. Lịch đến, sai số đo và ngưỡng chấm được giữ cố định. Trạm công khai chỉ thấy ảnh hưởng lan truyền. Trong 4.608 ô-giờ tại vùng phát, 3.233 vượt ngưỡng, 1.375 dưới ngưỡng. **Cả bốn nhánh đều phát hiện 0/3.233 và báo nhầm 0/1.375**, ở cả hai đồng hồ và chế độ số đo. RMSE tái dựng cục bộ sạch giảm từ 18,8386 ở b xuống 17,7402 ở c và từ 21,3351 ở a xuống 20,1421 ở d. Sai số nhỏ hơn chưa đủ để kích hoạt cảnh báo.

Kiểm tra hậu nghiệm cho từng ô-giờ sự kiện xem tham chiếu cộng mức hiệu chỉnh tối đa 8 có chạm ngưỡng hay không. Với d, không trường hợp nào chạm được. Với c, tối đa 130/3.233 có thể chạm ngưỡng. Giới hạn này giải thích phần lớn sự kiện bị bỏ sót, chưa giải thích vì sao 130 ô-giờ còn lại cũng bị bỏ sót. Không thay ngưỡng hoặc cap sau khi xem kết quả.

[Theo world](evidence/S2/worlds.csv) · [KTC và hướng hiệu ứng](evidence/S2/contrasts.csv) · [Kiểm tra giới hạn hiệu chỉnh](evidence/reachability.json)

## S3. Xác nhận trên 12 world mới

Đã đăng ký trước 12 seed và một kiểm định t ghép cặp một phía ở mức 5%. Cùng 1.024 byte mỗi tiếp xúc, cùng lịch, bộ giải bình phương cắt đầu vào, bản đồ trạm và toán tử thời tiết. Nhánh tắt chỉ bỏ các quan sát công dân ngay trước bộ giải. Cả 12 world cho dự báo tắt trùng từng phần tử với cấu hình 512 byte ở cả hai đồng hồ. Tỷ lệ giao tính trên toàn kỳ, gồm cả bản ghi muộn.

| Cấu hình | Giao dữ liệu công dân | RMSE tái dựng | Recall tái dựng |
|---|---:|---:|---:|
| 512 byte | 0% | 2,0418 | 61,47% |
| 1.024 byte, bỏ tại bộ giải | 62,43% | 2,0418 | 61,47% |
| 1.024 byte, sử dụng | 62,43% | 1,8575 | 67,67% |
| 2.048 byte, sử dụng | 78,98% | 1,7403 | 71,15% |

**Kiểm định chính đạt.** RMSE tái dựng giảm 9,03% theo tỷ số hai trung bình. Hiệu bật−tắt là −0,1843, KTC 95% [−0,1983, −0,1704], cận trên một phía −0,1729, p = 4,73 × 10⁻¹², df = 11. Cả 12 cặp cùng chiều. Kiểm định dấu mô tả một phía cho p = 0,000244. RMSE trực tiếp giảm 4,67%, từ 2,0419 xuống 1,9465. Recall trực tiếp tăng 3,33 điểm phần trăm, recall tái dựng tăng 6,20 điểm. Mức 2.048 byte giảm 14,76% so với 512 byte, là so sánh mô tả thay đổi dung lượng.

**Lịch sử sửa lỗi.** Lượt đầu ghép nhầm dự báo giờ 0–623 với trường thật giờ 48–671. Sau khi thấy bất thường, đã loại toàn bộ điểm lượt đó, lưu riêng bản lỗi, thêm kiểm thử, công bố mã sửa rồi chạy lại mọi nhánh trên đúng 12 seed cũ. Đã đối chiếu toàn bộ đầu vào, trace, lịch nhận, số lượng, hash và ngưỡng giữa hai lượt. Có thể diễn giải kết quả theo kiểm định đã đăng ký với điều kiện công khai việc sửa sau khi thấy điểm lỗi. Đây là một bộ 12 world. Không tính lượt lỗi thành một thí nghiệm xác nhận khác.

So với mức giảm lịch sử 9,1% trên bốn world, kết quả mới gần tương đương về tỷ lệ, dù RMSE tuyệt đối khác. S3 dùng biến thể và cơ chế liên lạc khác nghiên cứu chung. Không gộp S3 với S1–S2, không suy rộng kết quả thành xác nhận ngoài thực địa.

[Kiểm định chính](evidence/S3_corrected/primary.json) · [12 cặp và các phân tích phụ](evidence/S3_corrected/paired.csv) · [Biên bản sửa lỗi](CORRECTION.md) · [Đối chiếu lượt chạy](evidence/clock_check.json)

## Phạm vi bàn giao

Xem [hướng dẫn chạy, thông tin từng nhánh và giả định](README.md), [đăng ký](protocol.json), [kiểm tra seed](seed_check.json) và [kiểm tra số cũ](evidence/history_check.json). Các bảng lưu cả số ô-giờ, tổng bình phương sai số, số phát hiện và báo nhầm để tái tính. Ba thư mục tạm pytest không đọc được khi quét seed. Phần lịch sử đọc được không có seed trùng. Không dùng kết quả của người phản biện làm số đo. Không chỉnh nội dung bản thảo.
