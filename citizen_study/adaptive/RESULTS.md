# AirProof · Nguồn ẩn khi động lực phải ước lượng và thiết bị có thể thông đồng

**Kết luận.** Khi động lực phải ước lượng, recall cảnh báo xác nhận tại nguồn tăng từ 27,46% lên 85,08% trên cùng 12 world. Tại nguồn, dữ liệu công dân giảm RMSE 66,36% so với nền công khai mới. Thông đồng tập trung gây 128 ô–giờ báo nhầm, giảm 84,83% so với 844 của thuật toán trước. Kết quả chưa đạt mục tiêu giảm 90%. Bộ kiểm định chung không đạt. Đặc biệt, khi thiết bị báo thấp 12 đơn vị, bộ xác nhận bỏ sót nhiều sự kiện thật.

## 1. Phạm vi kiểm chứng

Hai đăng ký fb08c23 và 928aa20 khóa đầu vào, thuật toán, 18 điều kiện và chỉ tiêu. 12 seed mới 2098433200–2098433211, mỗi world có 1.000 thiết bị, 672 giờ thu và 24 giờ xử lý cuối. Hai đồng hồ dùng 624 giờ chấm, tức 638.976 ô–giờ mỗi trường hợp. Đã hoàn thành 216 trường hợp và 72 đối chứng AP ghép cặp, không có cờ lỗi bộ giải AP. Dữ liệu phát triển đến từ sáu world cũ. Các kết quả tốt của S1, S2, S3 và bằng chứng cũ giữ nguyên.

Con số 17,14% thuộc [lô trước](../entrant/RESULTS.md). Cùng thuật toán đó đạt 27,46% trên lô này. Mọi hiệu báo cáo dưới đây tính trên cùng world mới. Chỉ có 12 đơn vị mô phỏng độc lập. Các ô và giờ trong một world không phải các mẫu độc lập. Chưa kiểm chứng trên dữ liệu thực. Ngưỡng sự kiện dùng phân vị 95% của trường thật trong 48 giờ đầu ở bước chấm. Chưa xác nhận ngưỡng vận hành ngoài thực địa.

## 2. Ước lượng động lực và giá trị dữ liệu công dân

Khi có nguồn ẩn 4 × 4 và không biết động lực thật, thuật toán mới dùng trạm công khai để ước lượng nền diện rộng, giữ tính cục bộ của quá trình lan truyền và dùng phần dư công dân để định vị nguồn. Trong bảng dưới, recall ở hàng có dữ liệu công dân đo cảnh báo riêng tại vùng phát. Hàng công khai đo trường nền vượt ngưỡng. Báo nhầm đếm riêng cảnh báo công dân trên toàn lưới.

| Phương pháp | Recall trực tiếp | Recall sau 6 giờ | RMSE tại nguồn | RMSE toàn lưới | Báo nhầm |
|---|---:|---:|---:|---:|---:|
| Nền công khai cũ | 0% | 0% | 19,758 | 3,675 | — |
| Nền công khai mới | 0% | 0% | 21,343 | 0,952 | — |
| Thuật toán công dân trước | 27,46% | 29,56% | 15,936 | 3,005 | 4.100 |
| Thuật toán trước với nền và hệ số lan truyền mới | 84,76% | 85,94% | 6,579 | 0,787 | 970 |
| Sàng lọc sớm | 94,99% | 95,47% | 3,266 | 0,773 | 1.149 |
| Xác nhận đầy đủ | **85,08%** | **86,96%** | **7,180** | **0,793** | **145** |

**Nguồn cải thiện.** Chỉ thay nền và hệ số lan truyền đã đưa recall từ 27,46% lên 84,76%. Bước xác nhận đầy đủ giảm báo nhầm từ 970 xuống 145 với chi phí RMSE tại nguồn tăng từ 6,579 lên 7,180. Không quy toàn bộ cải thiện cho cơ chế chống thông đồng. Phép thử này thay đồng thời nền và hệ số, chưa tách riêng hai yếu tố đó.

**Giá trị công dân trong S2.** So với chính nền mới khi không có bản ghi công dân, RMSE cục bộ giảm 14,163 đơn vị, KTC 95% [12,306, 16,020], 12/12 cặp tốt hơn. RMSE toàn lưới giảm khoảng 16,68%. Cảnh báo đúng 2.760/3.268 ô–giờ tại nguồn, trong đó nền mới chưa nhận diện ô nào. Recall trung bình theo world đạt 85,08%, KTC [77,36%, 92,80%]. Trung bình vừa vượt 85%, cận dưới chưa vượt 85%. Các giá trị gộp không phải trung bình theo world.

**Giới hạn.** Nền mới dùng giả định một vùng ô nhiễm rộng dạng Gaussian di chuyển. Cấu trúc này phù hợp bộ mô phỏng. Khi có nguồn ẩn, recall của riêng nền toàn lưới tăng từ khoảng 7,3% lên 96,3%, số ô–giờ báo nhầm của nền cũng tăng từ 985 lên 49.076. Trường đầy đủ có 49.238 ô–giờ báo nhầm. Con số 145 chỉ thuộc cảnh báo bổ sung. Khi không có nguồn ẩn, trường nền mới và trường xác nhận đều có 49.107 ô–giờ báo nhầm, cảnh báo bổ sung không phát sinh. Không đồng nhất hai loại đầu ra.

## 3. Thông đồng, sai lệch và độ trễ

| Điều kiện | H | Thuật toán trước | Sàng lọc sớm | Xác nhận mới |
|---|---:|---:|---:|---:|
| Báo nhầm thông đồng, nền danh định | 827 | 844 | 2.063 | 128 |
| Báo nhầm thông đồng, nền ước lượng | — | — | 2.054 | 123 |
| Báo nhầm +20 không có nguồn ẩn | 398 | 129 | 867 | 0 |
| Báo nhầm +12 không có nguồn ẩn | 0 | 41 | 210 | 0 |
| Precision toàn lưới +12 có nguồn ẩn | 72,79% | 70,05% | 78,77% | 92,87% |
| Recall tại nguồn +12 | 78,73% | 66,88% | 74,98% | 63,43% |
| Recall sạch tại nguồn, nền danh định | 84,00% | 84,55% | 94,14% | 86,93% |
| Trễ sạch từ lúc phát (giờ) | 7,25 | 5,75 | 3,67 | 6,25 |
| Trễ sạch từ lúc vượt ngưỡng (giờ) | 4,17 | 2,67 | 0,58 | 3,17 |
| Recall nguồn nhỏ 3 × 3 | 14,34% | 36,50% | 44,58% | 37,91% |

Số báo nhầm tính theo ô–giờ toàn lưới của cảnh báo riêng. Dấu gạch ngang là đối chứng không chạy cho điều kiện đó. Mỗi nhánh có cả kết quả tái dựng trong bảng tổng hợp. Ở +12 không có nguồn bổ sung, không có cảnh báo xác nhận, nên precision không xác định ở cả 12 world và tiêu chí hỗ trợ không đạt.

**Thông đồng.** Với nền danh định, 80/128 báo nhầm nằm trong một world, tám world không báo nhầm. Mức giảm so với H đạt 84,52%, so với thuật toán trước đạt 84,83%. Trước bước kiểm tra mâu thuẫn có 814 ô–giờ báo nhầm. Sau kiểm tra còn 115. Bổ sung nhánh nguồn nhỏ tăng lên 128. Trong thử nghiệm mô tả kết hợp hai nhóm gây sai lệch +12 và thông đồng, có 73 báo nhầm khi biết nền và 82 khi phải ước lượng. Hợp của hai nhóm có thể vượt 20% tổng thiết bị. Khi sai lệch +20, giảm trung bình 33,17 ô–giờ so với H, kiểm định dấu một phía p = 0,000244. Không suy rộng thành bảo đảm loại mọi thông đồng.

**Chi phí của xác minh.** Với nền ước lượng và +12 có nguồn, precision toàn lưới 92,51% đi cùng recall tại nguồn 61,78%. Với nền danh định và −12, recall tại nguồn giảm từ 85,09% ở sàng lọc xuống 13,73% khi xác nhận, chỉ còn 6/12 world phát hiện đúng. Trong 24 giờ bơm nguồn, 142/182 đề xuất đã qua bước kiểm tra ban đầu gặp mâu thuẫn nghiêm trọng. Khi sạch là 0/218. Kiểm tra sai lệch âm có thể diễn giải số đo bị hạ như bằng chứng phản bác nguồn thật. Không thay thế cơ chế cũ một cách đồng loạt.

**Độ trễ.** Ngưỡng thật bị vượt sau trung bình 3,08 giờ từ lúc phát. Mục tiêu 3 giờ từ lúc phát không thể đạt trên lô này theo định nghĩa lần đúng đầu tiên. Trễ sau khi vượt ngưỡng của bước sàng lọc là 0,58 giờ, của xác nhận là 3,17 giờ, cao hơn mục tiêu 1,5 giờ và kém thuật toán trước 0,50 giờ. Sàng lọc sớm chưa được phép dùng thay xác nhận.

**Nguồn nhỏ.** Nhánh riêng tăng recall trực tiếp từ 37,57% lên 37,91%, tái dựng từ 44,33% lên 46,56%. Cảnh báo đúng 360/1.401 ô–giờ, trong đó 302 ô–giờ nằm ngoài phần nền đã nhận diện. Khi phải ước lượng nền, recall trực tiếp 34,20%. Nguồn 2 × 2 cho 50,29% trên 9 world có sự kiện. Nguồn ngắt quãng cho 18,17% trên 4 world. Không dùng hai nhóm này để thay thế chỉ tiêu 50% đã khóa cho nguồn 3 × 3.

## 4. Kiểm định chính và quyết định

| Hiệu theo chiều có lợi | Trung bình | KTC 95% | Thắng / hòa / thua | p một phía |
|---|---:|---:|---:|---:|
| Tăng recall nguồn ẩn, nền ước lượng so với trước | 57,62 điểm % | [37,56, 77,69] | 11 / 0 / 1 | 0,00317 |
| Giảm RMSE tại nguồn so với nền mới | 14,16 | [12,31, 16,02] | 12 / 0 / 0 | 0,000244 |
| Giảm báo nhầm thông đồng so với trước | 59,67 | [−1,35, 120,68] | 8 / 3 / 1 | 0,01953 |
| Giảm báo nhầm thông đồng so với H | 58,25 | [1,79, 114,71] | 10 / 1 / 1 | 0,00586 |
| Tăng recall nguồn nhỏ so với H | 23,57 điểm % | [4,12, 43,02] | 9 / 3 / 0 | 0,00195 |
| Tăng recall sạch nền danh định so với H | 2,93 điểm % | [−3,58, 9,44] | 8 / 0 / 4 | 0,19385 |

Kiểm định dấu một phía xét chiều cải thiện của cặp khác 0. Khoảng t mô tả xét trung bình mọi cặp và không điều chỉnh đa so sánh. Cần cả sáu kiểm định đạt 0,05. Năm đạt, điều kiện chung chưa đạt. Recall tái dựng sạch 86,71% và khi ước lượng động lực 86,96% đều dưới mục tiêu 90%. Các ngưỡng không đổi.

AP gốc, giới hạn hiệu chỉnh 8, đường kính 16, điều phối DTN, phân bổ, DP và biên nhận giữ nguyên. Trường phụ ghép AP có đường kính tối đa 52. Trường phụ cộng trên nền công khai cố định có đường kính tối đa 36. Cận điểm khi thay một định danh chỉ áp dụng với đề xuất và các điểm khác cố định. Không gán bảo đảm DP hoặc ổn định suốt lịch sử cho trường phụ.

[Thiết kế](design.json) · [Phương pháp, bảo đảm và tái tạo](METHODS.md) · [Kiểm định chính](results/primary.json) · [Theo world](results/worlds.csv) · [Tổng hợp](results/summary.csv) · [Hiệu ghép cặp](results/contrasts.csv) · [Kiểm tra số liệu](../adaptive_audit.py) · [Dựng lại quyết định](../adaptive_trace_audit.py)
