# Báo Cáo Kỹ Thuật: Hệ Thống Trả Lời Câu Hỏi Qua Ảnh (Visual Question Answering - VQA)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-ResNet18-brightgreen?logo=pytorch)](https://pytorch.org/vision/stable/models.html)
[![Gradio](https://img.shields.io/badge/UI-Gradio-orange?logo=gradio)](https://gradio.app/)

---

## 📑 Mục Lục
1. [Giới Thiệu Tổng Quan](#1-giới-thiệu-tổng-quan)
2. [Video Demo Hệ Thống](#2-video-demo-hệ-thống)
3. [Nguồn Dữ Liệu & Thống Kê](#3-nguồn-dữ-liệu--thống-kê)
4. [Kiến Trúc Hệ Thống (CNN-RNN với Bahdanau Attention)](#4-kiến-trúc-hệ-thống-cnn-rnn-với-bahdanau-attention)
5. [Quá Trình Huấn Luyện & Cấu Hình Siêu Tham Số](#5-quá-trình-huấn-luyện--cấu-hình-siêu-tham-số)
6. [Kết Quả Đánh Giá & Chỉ Số Độ Đo (Evaluation Metrics)](#6-kết-quả-đánh-giá--chỉ-số-độ-đo-evaluation-metrics)
7. [Cấu Trúc Thư Mục Dự Án](#7-cấu-trúc-thư-mục-dự-án)
8. [Hướng Dẫn Cài Đặt & Sử Dụng](#8-hướng-dẫn-cài-đặt--sử-dụng)

---

## 1. Giới Thiệu Tổng Quan

**Visual Question Answering (VQA)** là một bài toán phức tạp và tiên tiến trong lĩnh vực Trí tuệ Nhân tạo, đòi hỏi sự kết hợp đa phương thức (Multimodal) giữa **Thị giác Máy tính (Computer Vision - CV)** và **Xử lý Ngôn ngữ Tự nhiên (Natural Language Processing - NLP)**.

Hệ thống nhận đầu vào là một bức ảnh (Image) và một câu hỏi bằng văn bản tự do (Natural Language Question) liên quan đến nội dung bức ảnh đó. Nhiệm vụ của mô hình là phân tích các đặc trưng hình ảnh, đối chiếu với ngữ nghĩa câu hỏi để tổng hợp và đưa ra câu trả lời chính xác nhất.

**Ví dụ thực tế:**
- **Ảnh đầu vào:** Một chú chó đang chơi đùa trên bãi cỏ.
- **Câu hỏi:** *"What is the dog doing?"*
- **Câu trả lời dự đoán:** *"Playing"*

Dự án này triển khai và so sánh hai kiến trúc học sâu: một mô hình baseline (CNN-RNN truyền thống) và một mô hình nâng cao tích hợp cơ chế **Bahdanau Attention** giúp tập trung sự chú ý vào các vùng ảnh quan trọng tương ứng với từ khóa trong câu hỏi. Toàn bộ quy trình được đóng gói với giao diện người dùng trực quan trên nền tảng Gradio.

---

## 2. Video Demo Hệ Thống

Bấm vào hình ảnh dưới đây để xem video demo chi tiết về cách hệ thống hoạt động thực tế trên giao diện web Gradio:

[![Demo VQA System](https://img.youtube.com/vi/tvIIdeyWkQE/0.jpg)](https://www.youtube.com/watch?v=tvIIdeyWkQE)

---

## 3. Nguồn Dữ Liệu & Thống Kê

Dữ liệu huấn luyện và kiểm thử được xây dựng dựa trên bộ dữ liệu chuẩn mực **FSVQA (Free-form and Open-ended Visual Question Answering)** kết hợp với tập hình ảnh gốc từ dự án **MS COCO 2014**.

### 📊 Đặc điểm & Tiền xử lý dữ liệu
- **Hình ảnh (MS COCO 2014):** Bao gồm các tập ảnh `train2014` và `val2014`. Mỗi ảnh được chuẩn hóa kích thước về $(224 \times 224)$, chuyển đổi tensor và chuẩn hóa theo phân phối ImageNet `(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.
- **Câu hỏi & Nhãn (FSVQA Annotations):** Dữ liệu câu hỏi và câu trả lời được chuẩn hóa chữ thường, loại bỏ dấu câu và mã hóa từ vựng (Numericalization) thông qua bộ tách từ `nltk.word_tokenize`.
- **Xây dựng Từ điển (Vocabulary):** Từ điển câu hỏi (`q_vocab`) và câu trả lời (`a_vocab`) được xây dựng từ tập huấn luyện với ngưỡng tần suất xuất hiện tối thiểu (Minimum Frequency Threshold) là 3 nhằm lọc bỏ các từ hiếm/nhiễu.

### 📈 Thống kê chi tiết tập dữ liệu:
- **Số lượng mẫu huấn luyện (Train Set):** 100,000 cặp (Ảnh - Câu hỏi - Trả lời).
- **Số lượng mẫu kiểm chứng (Validation Set):** 10,000 cặp.
- **Kích thước Từ điển Câu hỏi (Q-Vocab Size):** 4,545 tokens.
- **Kích thước Từ điển Trả lời (A-Vocab Size):** 5,301 tokens.
- **Độ dài chuỗi tối đa (Max Sequence Length):** Câu hỏi: 15 tokens | Câu trả lời: 25 tokens.

---

## 4. Kiến Trúc Hệ Thống (CNN-RNN với Bahdanau Attention)

Hệ thống được thiết kế theo mô hình Encoder-Decoder đa phương thức, kết hợp bộ trích xuất đặc trưng hình ảnh CNN và bộ giải mã ngôn ngữ RNN:

```
[Hình Ảnh Input] ──> [CNN Encoder (ResNet-18)] ──> [Đặc trưng Không gian 512 x H x W]
                                                             │
                                                             ▼ (Bahdanau Attention) <──┐
[Câu Hỏi Input]  ──> [Question Encoder (LSTM)] ──> [Đặc trưng Câu hỏi q_hidden]        │
                                                             │                         │
                                                             ▼                         │
                                           [Decoder LSTM (Generative)] ────────────────┘
                                                             │
                                                             ▼
                                                  [Câu Trả Lời Output]
```

### 🔍 4.1. CNN Encoder (Bộ mã hóa Hình ảnh)
- Sử dụng kiến trúc **ResNet-18** đã được huấn luyện trước trên ImageNet (`ResNet18_Weights.IMAGENET1K_V1`).
- **Cơ chế đóng băng trọng số (Transfer Learning):** Đóng băng toàn bộ các tầng tích chập ban đầu, chỉ mở khóa (unfreeze) tầng tích chập cuối cùng (`cnn[-1]`) để tinh chỉnh theo miền dữ liệu VQA.
- **Khác biệt kiến trúc:**
  - *Mô hình Không Attention:* Trích xuất vector đặc trưng toàn cục $(Batch, 512)$ sau tầng pooling.
  - *Mô hình Có Attention:* Bỏ qua tầng pooling cuối (`[:-2]`), giữ lại bản đồ đặc trưng không gian $(Batch, 512, H, W)$ và chuyển vị thành $(Batch, H \times W, 512)$.

### 🔍 4.2. Question Encoder (Bộ mã hóa Câu hỏi)
- **Embedding Layer:** Chuyển đổi các token câu hỏi thành vector nhúng kích thước 256.
- **LSTM Layer:** Mạng bộ nhớ ngắn hạn dài (LSTM) nhận chuỗi vector nhúng và trích xuất trạng thái ẩn cuối cùng `q_hidden` kích thước 512, đại diện cho toàn bộ ngữ nghĩa câu hỏi.
- Tích hợp lớp `Dropout(0.3)` để tăng cường khả năng tổng quát hóa.

### 🔍 4.3. Bahdanau Attention Mechanism (Cơ chế Chú ý)
- Hoạt động như một cầu nối động giữa hình ảnh và ngôn ngữ.
- Nhận đầu vào là bản đồ đặc trưng hình ảnh $(Batch, H \times W, 512)$ và trạng thái ẩn hiện tại của Decoder `dec_hidden` $(Batch, 512)$.
- Tính toán ma trận trọng số phân phối chú ý (Attention Weights) thông qua các tầng biến đổi tuyến tính (`W_h`, `W_s`) và hàm kích hoạt `tanh`, sau đó chuẩn hóa bằng `softmax`.
- Trả về vector ngữ cảnh (Context Vector) là tổng có trọng số của các vùng ảnh, giúp Decoder biết cần nhìn vào đâu trên ảnh khi sinh ra từ tiếp theo.

### 🔍 4.4. Generative Decoder LSTM (Bộ giải mã Trả lời)
- Mô hình hoạt động theo cơ chế tự hồi quy (Autoregressive), dự đoán từng từ một cho đến khi gặp token kết thúc `<EOS>` hoặc đạt độ dài tối đa 25.
- **Mô hình Không Attention:** Đầu vào LSTM là vector nhúng của từ trước đó (256). Trạng thái ẩn khởi tạo được tổng hợp từ ảnh và câu hỏi qua một tầng Linear.
- **Mô hình Có Attention:** Đầu vào LSTM là sự ghép nối (Concatenation) giữa vector nhúng của từ (256) và vector ngữ cảnh từ Attention (512), tạo thành vector kích thước 768.
- **Output Layer:** Tầng Linear chiếu trạng thái ẩn sang không gian từ vựng câu trả lời (5,301 classes).

---

## 5. Quá Trình Huấn Luyện & Cấu Hình Siêu Tham Số

Quá trình huấn luyện áp dụng nhiều kỹ thuật tối ưu hóa hiện đại nhằm tăng tốc độ hội tụ và ngăn ngừa hiện tượng quá khớp (Overfitting).

### ⚙️ Bảng Cấu Hình Siêu Tham Số (Hyperparameters)

| Tham số | Giá trị | Giải thích / Ghi chú |
| :--- | :---: | :--- |
| **Pre-trained CNN** | `ResNet-18` | Trọng số chuẩn `IMAGENET1K_V1`, fine-tune block cuối |
| **Kích thước Embedding** | 256 | Chiều vector nhúng từ vựng cho cả Q và A |
| **Kích thước Hidden LSTM**| 512 | Số chiều trạng thái ẩn của các tầng LSTM |
| **Kích thước Attention** | 256 | Số chiều không gian chiếu nội bộ của Bahdanau Attention |
| **Số Epochs tối đa** | 20 | Số chu kỳ duyệt qua toàn bộ dữ liệu huấn luyện |
| **Batch Size** | 128 | Kích thước lô huấn luyện trên GPU |
| **Learning Rate (LR)** | $1 \times 10^{-3}$ | Tốc độ học ban đầu với thuật toán tối ưu Adam |
| **Weight Decay** | $1 \times 10^{-5}$ | Hệ số chuẩn hóa L2 (L2 Regularization) |
| **Dropout Ratio** | 0.3 | Tỷ lệ ngắt kết nối ngẫu nhiên tại Encoder và Decoder |
| **LR Scheduler** | `ReduceLROnPlateau`| Giảm LR đi một nửa (factor 0.5) nếu Val Loss không giảm sau 2 epochs |
| **Early Stopping Patience**| 5 | Dừng sớm nếu Val Loss không được cải thiện trong 5 epochs liên tiếp |
| **Teacher Forcing Ratio** | `0.7 -> 0.0` | Tỷ lệ ép buộc giáo viên giảm dần 0.05 mỗi epoch (`max(0, 0.7 - 0.05*ep)`) |
| **Precision** | `AMP (FP16)` | Huấn luyện độ chính xác hỗn hợp tự động với `GradScaler` |

---

## 6. Kết Quả Đánh Giá & Chỉ Số Độ Đo (Evaluation Metrics)

Hệ thống được đánh giá chặt chẽ trên tập Validation (10,000 mẫu) qua từng Epoch. Chỉ số chính để đo lường chất lượng sinh văn bản là **BLEU Score** (Bilingual Evaluation Understudy) bao gồm **BLEU-1** (độ chính xác đơn từ) và **BLEU-4** (độ chính xác cụm 4 từ).

### 🏆 6.1. Kết Quả Mô Hình Không Attention (Baseline)
Mô hình hoàn tất 20 Epochs. Dưới đây là bảng theo dõi chi tiết quá trình huấn luyện:

| Epoch | Train Loss | Validation Loss | BLEU-1 | BLEU-4 | Teacher Forcing | Ghi chú |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 3.9471 | 4.8966 | 0.243 | 0.015 | 0.70 | Khởi tạo ban đầu |
| 5 | 3.3227 | 4.2936 | 0.228 | 0.028 | 0.50 | Đang giảm Teacher Forcing |
| 10 | 3.4528 | 3.8583 | 0.278 | 0.043 | 0.25 | Bắt đầu học được cấu trúc câu |
| 15 | 2.0442 | 2.2830 | 0.552 | 0.262 | 0.00 | Không dùng Teacher Forcing |
| 18 | 1.6786 | 2.0775 | 0.592 | 0.317 | 0.00 | Hội tụ ổn định |
| **20 (Best)** | **1.5138** | **1.9907** | **0.615** | **0.341** | **0.00** | **Mô hình tốt nhất (Baseline)** |

- **Nhận xét:** Mô hình baseline đạt BLEU-1 là **61.5%** và BLEU-4 là **34.1%**. Khi Teacher Forcing giảm về 0 (từ Epoch 15), mô hình tự học cách sinh chuỗi khá tốt nhưng vẫn hạn chế khi đối diện các câu hỏi cần định vị vùng ảnh chi tiết.

### 🏆 6.2. Kết Quả Mô Hình Có Bahdanau Attention (Advanced)
Mô hình với cơ chế Attention cho thấy tốc độ hội tụ vượt trội và đạt hiệu năng tối ưu sớm hơn. Mô hình kích hoạt Early Stopping tại Epoch 18 để tránh overfitting:

| Epoch | Train Loss | Validation Loss | BLEU-1 | BLEU-4 | Teacher Forcing | Ghi chú |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 3.6423 | 3.6381 | 0.414 | 0.131 | 0.70 | Khởi tạo vượt trội hơn Baseline |
| 4 | 1.6494 | 2.0013 | 0.664 | 0.406 | 0.55 | Đạt mức hiệu năng cao rất sớm |
| 8 | 0.9983 | 1.4922 | 0.744 | 0.519 | 0.35 | Tiếp tục cải thiện mạnh mẽ |
| 12 | 0.7655 | 1.3537 | 0.754 | 0.535 | 0.15 | Gần đạt đỉnh |
| **13 (Best)** | **0.7229** | **1.3504** | **0.753** | **0.535** | **0.10** | **Mô hình tốt nhất (Best Val Loss)** |
| 16 | 0.5844 | 1.3757 | 0.759 | 0.540 | 0.00 | Bắt đầu có dấu hiệu Overfitting nhẹ |
| 18 | 0.3657 | 1.4241 | 0.763 | 0.554 | 0.00 | Kích hoạt Early Stopping |

### 📊 6.3. Bảng So Sánh Hiệu Năng Tổng Thể

| Kiến trúc Mô hình | Best Val Loss | BLEU-1 | BLEU-4 | Số lượng Tham số | Kích thước File |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN-RNN (Không Attention)** | 1.9907 | 61.50% | 34.10% | ~21.1 M | 80.5 MB (`best_model_noattn.pth`) |
| **CNN-RNN (Có Bahdanau Attention)**| **1.3504** | **75.30%** | **53.50%** | ~21.9 M | 83.6 MB (`best_model_attn.pth`) |

- **Đánh giá chuyên sâu:** Việc bổ sung cơ chế Bahdanau Attention giúp giảm Validation Loss từ `1.99` xuống `1.35`. Đồng thời, chỉ số BLEU-1 tăng mạnh **+13.8%** (đạt 75.3%) và BLEU-4 tăng vượt bậc **+19.4%** (đạt 53.5%). Điều này minh chứng rõ ràng vai trò của Attention trong việc giúp mô hình trích xuất đúng thông tin hình ảnh để trả lời chính xác các câu hỏi phức tạp.

---

## 7. Cấu Trúc Thư Mục Dự Án

```text
├── VQA_pretrained_model.ipynb   # Notebook chi tiết toàn bộ quy trình tải dữ liệu, tiền xử lý, định nghĩa lớp và huấn luyện
├── demo.py                      # Mã nguồn ứng dụng web trực quan xây dựng bằng Gradio
├── best_model_attn.pth          # Trọng số mô hình tốt nhất tích hợp Bahdanau Attention (83.6 MB)
├── best_model_noattn.pth        # Trọng số mô hình tốt nhất không sử dụng Attention (80.5 MB)
├── .gitignore                   # Cấu hình loại bỏ file môi trường ảo và bộ nhớ đệm
└── README.md                    # Báo cáo kỹ thuật và tài liệu hướng dẫn toàn diện
```

---

## 8. Hướng Dẫn Cài Đặt & Sử Dụng

### 🛠️ 8.1. Cài đặt Môi trường
Dự án yêu cầu Python 3.10 trở lên. Khuyến nghị sử dụng môi trường ảo (`venv` hoặc `conda`). Cài đặt các thư viện phụ thuộc thông qua `pip`:

```bash
pip install torch torchvision numpy pillow gradio nltk matplotlib pandas
```

*Lưu ý: NLTK cần tải bộ dữ liệu tách từ `punkt`. Hệ thống trong file `demo.py` và notebook đã được cấu hình tự động tải (`nltk.download('punkt')`).*

### 🧠 8.2. Huấn luyện lại Mô hình (Tùy chọn)
Để chạy lại toàn bộ quy trình tiền xử lý dữ liệu, xây dựng từ điển và huấn luyện mô hình từ đầu, bạn có thể mở và thực thi lần lượt các cell trong file Jupyter Notebook:
`VQA_pretrained_model.ipynb`

Notebook đã được tối ưu hóa để chạy trên môi trường có GPU (như Google Colab, máy cá nhân có card NVIDIA CUDA). Các mô hình sau khi huấn luyện sẽ tự động lưu trọng số tốt nhất vào các file `.pth`.

### 💻 8.3. Khởi chạy Giao diện Demo (Gradio Web UI)
Để trải nghiệm trực tiếp khả năng trả lời câu hỏi qua ảnh của mô hình Attention tốt nhất, hãy chạy lệnh sau tại thư mục gốc của dự án:

```bash
python demo.py
```

Hệ thống sẽ tự động tải trọng số từ file `best_model_attn.pth`, khởi tạo một máy chủ cục bộ và mở giao diện web trực quan tại địa chỉ `http://127.0.0.1:7860`. Tại đây, bạn có thể tải lên bất kỳ bức ảnh nào, đặt câu hỏi bằng tiếng Anh và nhận câu trả lời tức thì từ mô hình trí tuệ nhân tạo.
