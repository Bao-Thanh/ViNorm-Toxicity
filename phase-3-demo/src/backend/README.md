# API cục bộ

- GET /api/status trả về thiết bị và tệp còn thiếu theo nhánh.
- POST /api/analyze nhận JSON gồm text hoặc csv và danh sách methods tùy chọn. E0 luôn được thêm.
- Ví dụ hợp lệ là `{"text":"mình ko mua","methods":["E0","E1","E3"]}` hoặc `{"csv":"content\nchào bạn"}`.
- items chứa văn bản và dự đoán theo dòng. prediction và probability là null khi không phân loại được. errors ghi lỗi từng nhánh. Ngưỡng lấy từ checkpoint. ms tính theo phương pháp trên cả yêu cầu. total_ms bao gồm nạp PhoBERT lần đầu.
- Chỉ chấp nhận Host của địa chỉ loopback do máy chủ in ra. Yêu cầu có Origin phải cùng nguồn. Các lượt suy luận được xử lý tuần tự để hạn chế sử dụng RAM.
