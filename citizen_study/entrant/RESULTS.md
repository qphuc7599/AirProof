# AirProof · Kiểm chứng độc lập sau khi sửa nhận diện người đi vào vùng nguồn

**Kết luận cho S2 và S15.** Bản sửa phát hiện sớm hơn trong cả 12 world so với cùng thuật toán mắc lỗi. Recall trường nồng độ nội bộ tại nguồn 4 × 4 tăng từ 77,76% lên 88,10%. Kiểm chứng bằng người mới đến cũng cho phép thêm tín hiệu giả khi các thiết bị thông đồng tập trung. Chưa đạt đồng thời ba kiểm định chính so với H. Giữ nguyên trường AP và các bảo đảm gốc. Không đề xuất thay AP hoặc H bằng nhánh này trong toàn bộ điều kiện.

## Mã, dữ liệu và phạm vi

[Đăng ký](design.json) ở 6f1fae3 và mã chấm ở ca60dca trước khi chấm bản sửa. Khóa 12 seed từ 2098432800 đến 2098432811. Không dùng các seed của [lô trước](../followup/RESULTS.md) làm xác nhận cho bản sửa. Độc lập ở cấp world mô phỏng, cùng bộ sinh và các dạng can thiệp đã định trước. Không phải xác nhận ngoài thực địa. [Kiểm tra seed](seed_check.json) không thấy trùng trong phần lịch sử đọc được. Ba thư mục tạm pytest không đọc được.

Mỗi world có 1.000 thiết bị, 672 giờ thu, 24 giờ xử lý cuối, 48 giờ đầu dùng cho hiệu chuẩn. Mỗi kịch bản có 638.976 ô–giờ chấm. Dùng đồng hồ chọn bản ghi, ghép cùng lịch vận chuyển và cùng số đo giữa các thuật toán. Các thay đổi giá trị ở bước mô phỏng lại không tạo biên nhận mới. Chỉ nguồn chính và các đối chứng tương ứng có trường AP gốc. Ở mười kịch bản khác, trường là nền vật lý cộng phần tăng ước lượng. So sánh cảnh báo riêng để tránh gộp hai loại trường. Ngưỡng sự kiện từ phân vị 95% của trường thật trong 48 giờ đầu chỉ dùng khi chấm.

[Mã cũ](../followup_field.py) yêu cầu lần đầu xuất hiện tại vùng lân cận sau khi khởi phát và đã xuất hiện ở cùng tập quan sát trước đó. Điều kiện này không thể đúng. [Mã sửa](../entrant_field.py) lấy mẫu gần nhất trước khởi phát trong lịch sử 72 giờ đã có tại đồng hồ đánh giá. Vị trí đó phải ở ngoài vùng phát ước lượng. Sau đó kiểm tra lần đầu quan sát bên trong vùng phát từ khi khởi phát, yêu cầu muộn hơn thời điểm khởi phát. Không đọc vị trí thật của nguồn. Giữ nguyên kiểm tra hai nhóm định danh, trọng số, ngưỡng 9/4/1, biên cho một định danh, ước lượng cường độ và giới hạn đầu ra.

Trong cùng lượt tính, legacy_margin dùng quy tắc cũ chỉ dựa trên vành ngoài. margin là ứng viên đã sửa. Hai nhánh dùng chung đề xuất. Trên 16 kịch bản, bản sửa cho qua thêm 919 đề xuất trực tiếp và loại 6 đề xuất từng được chấp nhận. Đây là số quyết định theo giờ, chưa phải số ô vượt ngưỡng. Tại nguồn chính sạch, thêm 74 quyết định và không loại quyết định nào. Trong kịch bản thông đồng, thêm 55 quyết định và không loại quyết định nào.

## So sánh trên cùng 12 world

Các cột recall, precision và trễ lấy trung bình theo world. Tái dựng có thêm sáu giờ chờ. Trễ tính theo cảnh báo đúng đầu tiên ở vùng phát. Báo nhầm là tổng ô–giờ âm bị cảnh báo trên toàn lưới ở đồng hồ trực tiếp. H là đối chứng đã kiểm chứng trước đây và được đánh giá trên đúng các world mới. Các hàng trung gian chỉ mô tả tác động từng bước.

| Phương pháp | Recall 4 × 4 | Tái dựng | Trễ (giờ) | Recall 3 × 3 | Thông đồng | +20 | +12 không nguồn |
|---|---:|---:|---:|---:|---:|---:|---:|
| AP gốc | 0% | 0% | Không phát hiện | — | — | — | — |
| G | 90,36% | 92,38% | 6,25 | 40,21% | 1.904 | 4.962 | 253 |
| H | 83,77% | 87,93% | 7,25 | 7,00% | 927 | 401 | 0 |
| Đa kích thước | 91,16% | 93,14% | 4,33 | 39,42% | 991 | 509 | 199 |
| Xác minh cũ | 88,58% | 90,63% | 5,83 | 34,30% | 841 | 287 | 75 |
| Xác minh đã sửa | 90,34% | 92,40% | 4,83 | 39,42% | 972 | 450 | 171 |
| Có biên, mã cũ | 77,76% | 81,36% | 8,75 | 26,47% | 423 | 33 | 0 |
| **Có biên, đã sửa** | **88,10%** | **90,73%** | **5,67** | **37,51%** | **784** | **240** | **73** |

**Hiệu của việc sửa mã.** So với cùng nhánh có biên trước sửa, thời gian phát hiện giảm 3,08 giờ, khoảng t 95% [2,21, 3,96]. Recall sạch tăng 10,34 điểm phần trăm [4,45, 16,23]. Cả hai chỉ số cải thiện ở 12/12 cặp. Recall cảnh báo 3 × 3 tăng 11,04 điểm [0,87, 21,21]. Số ô–giờ báo nhầm khi thông đồng tăng 361. Có 9 world tăng và 3 hòa. Xem [hiệu ghép cặp bổ sung](../entrant_live_effects.csv). Các khoảng t mô tả không điều chỉnh đa so sánh.

**Kiểm định chính so với H.** Kiểm định dấu một phía loại cặp hòa khỏi mẫu số. Cả ba phép so sánh cần đạt p < 0,05. Không thay ứng viên hoặc kiểm định sau khi xem số liệu.

| Tiêu chí | Hiệu thuận lợi trung bình | KTC 95% | Tốt / hòa / xấu | p |
|---|---:|---:|---:|---:|
| Tăng recall trường sạch | 4,34 điểm % | [−4,61, 13,29] | 9 / 0 / 3 | 0,0730 |
| Tăng recall cảnh báo 3 × 3 | 30,51 điểm % | [14,87, 46,16] | 9 / 3 / 0 | 0,00195 |
| Giảm báo nhầm thông đồng mỗi world | 11,92 ô–giờ | [−0,79, 24,62] | 8 / 2 / 2 | 0,0547 |

## Những giới hạn còn lại

**Độ trễ.** Trong 12 world, lần đầu trường thật vượt ngưỡng lần lượt sau 5, 2, 3, 3, 3, 2, 3, 2, 4, 5, 4 và 4 giờ. Trung bình 3,33 giờ. Một lần đúng luôn xảy ra từ thời điểm này trở đi. Vì thế mục tiêu trung bình 3 giờ tính từ lúc phát không thể đạt trên chính lô này với định nghĩa đã khóa. Vẫn ghi nhận không đạt. Trễ trung bình sau khi vượt ngưỡng giảm từ 5,42 giờ ở mã cũ và 3,92 giờ ở H xuống 2,33 giờ. Mục tiêu 1,5 giờ vẫn chưa đạt.

**Nguồn nhỏ.** Với nguồn 3 × 3, ứng viên bắt được sự kiện trong 9/12 world, so với 3/12 của H. Tổng 391/1.132 ô–giờ vượt ngưỡng được cảnh báo, trong đó 343 ô–giờ nằm ngoài những lần nền vật lý đã báo. Recall trung bình 37,51% dưới mục tiêu 50%. Nguồn 2 × 2 đạt 40,65% trên 8 world có sự kiện, nguồn ngắt quãng đạt 21,98% trên 7 world. Các world không có ô vượt ngưỡng không cho phép tính recall. Tỷ lệ gộp khác trung bình theo world.

**Thông đồng và sai lệch.** So với H, giảm 15,43% báo nhầm khi thông đồng tập trung và 40,15% khi sai lệch +20. Mục tiêu là 90% mỗi loại. Khi có nguồn và sai lệch +12, precision toàn lưới là 79,67% so với 77,51% của H và mục tiêu 85%. Khi không có nguồn bổ sung và sai lệch +12, có 2 dương đúng và 73 báo nhầm. Precision trung bình chỉ 1,00% trên 5 world có cảnh báo. Bảy world không có mẫu số. Không đạt điều kiện 70% trên cả 12 world. Sau khi loại trùng AP còn 70 báo nhầm mới. Cận trên một phía 95% của phần FPR tăng thêm là 0,0000193, dưới 0,002. FPR toàn lưới nhỏ không bảo đảm precision cao khi số cảnh báo ít. Ở hai trường hợp không nguồn sạch và −12, không có cảnh báo bổ sung.

**S2 và giá trị đo công dân.** Với động lực nền danh định đã biết, cả AP và chạy tiến công khai đều bỏ lỡ sự kiện 4 × 4. Trường phụ bắt đúng 2.853/3.218 ô–giờ và giảm RMSE cục bộ từ 18,292 của AP xuống 5,060, tương ứng 72,34%. Precision sạch tại vùng phát là 99,38% nhưng trên toàn lưới chỉ 80,21%, dưới 90,88% của H. Với nguồn ẩn, RMSE toàn lưới của trường phụ là 1,783 và của chạy tiến là 0,765. Không suy rộng lợi ích tại nguồn ra toàn lưới. Khi ước lượng động lực từ 48 giờ đầu và dùng các trạm công khai, RMSE toàn lưới giảm từ 3,713 của nền ước lượng xuống 3,063. Recall cảnh báo tại nguồn chỉ còn 17,14%, so với 4,89% của mã lỗi. G và H dùng hệ số khuếch tán danh định trong khi ứng viên mới dùng hệ số ước lượng ở hai kịch bản này. Không dùng G hay H để kết luận hơn kém trong điều kiện chưa biết động lực.

## Bảo đảm và tái tạo

Không có cờ lỗi bộ giải trong 72 lượt AP. Bản sửa đọc dữ liệu đã chọn và không phản hồi vào bộ giải AP, DTN, phân bổ, công bố DP hay biên nhận. Cận 16 của AP gốc giữ nguyên. Cận 52 thuộc trường phụ nội bộ. Biên 24 cho một định danh chỉ bảo vệ ngưỡng điểm với đề xuất và điểm các định danh còn lại cố định. Người đi vào vùng có thể thông đồng. Không suy ra bảo đảm chống thông đồng từ cận này.

[Phương pháp và lệnh chạy](../followup/METHODS.md) · [Quy tắc và kết quả chính](results/primary.json) · [Dữ liệu theo world](results/worlds.csv) · [Tổng hợp](results/summary.csv) · [So sánh ghép cặp](results/contrasts.csv) · [Mã kiểm tra](../source_crosscheck.py) · [Tổng kiểm](checksums.json).

Chạy thêm python entrant_effects.py để xuất bảng hiệu ghép cặp bổ sung. Kết quả trên dùng CPU Intel Core i5-12450HX, Windows, Python 3.13.2, ngày 01/01/2027 theo đồng hồ máy chạy. Không chỉnh bản thảo hoặc dữ liệu lịch sử.
