# ViNorm · Kiểm duyệt bình luận tiếng Việt

Ứng dụng chạy trên máy cá nhân. Mỗi bình luận đi qua E0 (giữ nguyên), E1 (từ điển), E2 (BARTpho) và E3 (Transformer chọn cách sửa). PhoBERT dùng chung trọng số và ngưỡng đã chọn trên dev để dự đoán từng phiên bản. Người dùng có thể tắt E1–E3 và tự quyết định giữ, xem lại hoặc ẩn.

## Mở ứng dụng

Sau khi cập nhật repo, mở **phase-3-demo/src/app.py** và bấm **Run Code**. Chương trình tự tìm môi trường phase-1-normalization/.venv và mở trình duyệt tại [127.0.0.1:8765](http://127.0.0.1:8765/). Nếu cổng bận, xem URL trong terminal. Giữ tiến trình chạy khi dùng ứng dụng. Dừng bằng Ctrl+C trong terminal hoặc Stop Code Run.

Nếu hai phase trước đã chạy được, bạn có thể dùng lại môi trường đó. Khi cần cài thư viện, chạy từ thư mục gốc repo bằng PowerShell với Python 3.12.

```powershell
$py = ".\phase-1-normalization\.venv\Scripts\python.exe"
& $py -m pip install -r .\phase-3-demo\requirements.txt
& $py .\phase-3-demo\src\app.py
```

Có thể thêm `--device cpu`, `--device cuda`, `--no-browser` hoặc `--port 9000`. Ứng dụng chỉ lắng nghe trên 127.0.0.1.

## Chuẩn bị checkpoint

| Nhánh | Nguồn |
|---|---|
| E0 | Văn bản nhập ban đầu |
| E1, E2, E3 | Các thư mục cùng tên trong phase-1-normalization/checkpoints/ |
| PhoBERT | phase-2-toxic-detection/checkpoints/phobert/ gồm model, tokenizer và selection.json |

Bấm trạng thái mô hình trên thanh đầu trang để kiểm tra tệp. Trạng thái đủ tệp chưa đảm bảo trọng số hợp lệ. Ứng dụng nạp mô hình khi sử dụng lần đầu và giữ trong RAM. Khởi động lại sau khi đổi checkpoint. Nếu thiếu PhoBERT, bạn chỉ xem được văn bản. Tệp pretrained chưa fine-tune không đủ để phân loại. Xem [Phase 1](../phase-1-normalization/) và [Phase 2](../phase-2-toxic-detection/) để huấn luyện. Không cần chép model hay dataset sang Phase 3.

## Kịch bản demo

1. Chọn ví dụ **Viết tắt**, quan sát chữ “ko” sau mỗi phương pháp. Bấm **Phân tích** hoặc Ctrl + Enter. Lần đầu có thể mất thời gian nạp model.
2. So sánh nhãn, xác suất lớp độc hại và mức tăng giảm theo điểm phần trăm so với E0. Vạch đứng là ngưỡng phân loại. Xác suất bằng hoặc vượt ngưỡng cho nhãn độc hại. Các giá trị hiển thị có làm tròn. Xác suất chưa được hiệu chỉnh.
3. Chuyển sang **Tệp CSV**, bấm **Tải mẫu**, rồi chọn CSV UTF-8 có cột content, text hoặc comment. Hỗ trợ dấu phẩy, chấm phẩy hoặc tab. Tối đa 100 câu, mỗi câu 1.000 ký tự, tổng yêu cầu JSON tối đa 1 MiB. ID là số thứ tự bình luận trong lô. PhoBERT có thể cắt câu dài theo max_length trong selection.json. Nếu vượt ngữ cảnh BARTpho, tách câu dài rồi thử lại.
4. Lọc các câu khác nhãn E0 để kiểm tra thay đổi. Quyết định **Giữ**, **Xem lại** hoặc **Ẩn** chỉ ghi vào phiên làm việc. Bấm lại để bỏ chọn. Ứng dụng không thay đổi nội dung trên nền tảng khác.
5. **Xuất CSV** tải toàn bộ lần phân tích đang xem, mỗi dòng ứng với một cặp bình luận và phương pháp. Cột method_batch_ms đo cả lô cho một phương pháp. Cột total_ms đo cả lần chạy, có thể gồm thời gian nạp mô hình. Giá trị lặp lại trên các dòng của cùng lô nên không cộng dồn. Trường văn bản có nguy cơ được bảng tính hiểu thành công thức được thêm dấu nháy đơn ở đầu.

Lịch sử giữ tối đa 10 lượt trong bộ nhớ trang. Tải lại trang sẽ mất lịch sử và quyết định chưa xuất. Ứng dụng không lưu bình luận vào nhật ký hay gửi tới dịch vụ AI bên ngoài. CSV tải về có nội dung bình luận, cần giữ riêng tư.

Đổi nhãn chỉ là sự khác biệt giữa dự đoán. Để xác định đúng sai, dùng dữ liệu có nhãn và báo cáo của Phase 2.

## Kiểm thử

```powershell
& $py -m unittest discover -s .\phase-3-demo\src\tests -v
```

Kiểm thử sử dụng checkpoint nhỏ trong thư mục tạm. Các số liệu từ checkpoint thử không có giá trị đánh giá chất lượng mô hình thật.

## Chia sẻ trực tuyến trong buổi demo

Chạy trên máy đã train xong Phase 2. Dùng [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) cho buổi thử nghiệm. URL tạm thời và chỉ hoạt động khi máy chủ cùng đường hầm đang chạy. Không dùng URL này làm địa chỉ nộp bài cố định.

1. Trên Windows, tải [cloudflared bản Executable 64-bit](https://developers.cloudflare.com/tunnel/downloads/) rồi đặt trong C:\cloudflared. Giữ tên cloudflared-windows-amd64.exe hoặc đổi thành cloudflared.exe. Có thể bấm Run Code cho share.py mà không cần MSI hay sửa PATH. Chương trình ưu tiên biến CLOUDFLARED_EXE nếu đã đặt đường dẫn tuyệt đối, tiếp theo là PATH và cuối cùng là thư mục trên. Tệp trong Downloads chỉ được phát hiện để hướng dẫn di chuyển.
2. Tại thư mục gốc repo, chạy `.\phase-1-normalization\.venv\Scripts\python.exe .\phase-3-demo\src\share.py`. Không cần mở app.py trước. Chương trình nạp thử mô hình, mở cổng loopback riêng và khởi chạy cloudflared.
3. Chờ chương trình xác minh DNS và HTTPS. Nếu chỉ gặp lỗi DNS trong 9 giây, chương trình giữ đường hầm và cập nhật Pages để trình duyệt xác minh phiên. Với lỗi HTTPS hoặc sai mã phiên, chương trình thử tạo đường hầm khác sau khoảng 45 giây. Dùng link cuối cùng. Nếu thấy CHƯA XÁC MINH, hãy thử bằng mạng di động trước khi gửi.
4. Giữ máy kết nối Internet, không để máy ngủ. Thử từng câu trước vì lô CSV lớn hoặc mô hình chạy CPU có thể vượt thời gian chờ. Chỉ dùng dữ liệu được phép chia sẻ vì bình luận đi qua Cloudflare tới máy của bạn. Trọng số không được cung cấp qua API.
5. Nhấn Ctrl+C trong terminal để kết thúc. Chạy lại sẽ tạo địa chỉ mới. Nếu mạng chặn đường hầm, dùng app.py để chạy nội bộ.

Link HTTPS công khai, ai có link đều có thể dùng tài nguyên máy để phân tích bình luận và CSV mà không cần đăng nhập. Mỗi thời điểm chỉ nhận một yêu cầu phân tích. Không mở cổng trên router. Nếu cloudflared báo lỗi liên quan đến cấu hình có sẵn, xem giới hạn Quick Tunnel trong tài liệu Cloudflare.

### Địa chỉ cố định cho người xem

Mở [ViNorm](https://bao-thanh.github.io/ViNorm-Toxicity/). Trang chuyển sang URL Cloudflare hiện tại sau khi xác minh mã phiên trên máy đang chạy. Thanh địa chỉ sẽ đổi sang tên miền tạm. Khi máy ngoại tuyến hoặc GitHub đang cập nhật, trang hiển thị nút thử lại.

Khi đã xác minh HTTPS hoặc chỉ gặp lỗi DNS cục bộ, share.py dùng Git qua HTTPS để cập nhật riêng session.json công khai trên nhánh gh-pages của Bao-Thanh/ViNorm-Toxicity. Máy chia sẻ cần Git và tài khoản có quyền push. Nếu Git Credential Manager mở cửa sổ đăng nhập, hãy dùng tài khoản có quyền ghi vào repo. Không cần lưu token trong mã nguồn. Việc cập nhật dùng bản sao tạm và không chuyển nhánh đang làm việc. Nếu không push được, link Cloudflare trực tiếp vẫn hoạt động.

GitHub Pages phải xuất bản từ gh-pages, thư mục gốc. Có thể mất vài phút để phiên mới hiển thị. Chỉ chạy một phiên chia sẻ tại một thời điểm. Link và mã phiên là dữ liệu công khai trong lịch sử Git, không phải thông tin đăng nhập. Ctrl+C dừng đường hầm. Dùng app.py nếu chỉ cần chạy tại máy.
