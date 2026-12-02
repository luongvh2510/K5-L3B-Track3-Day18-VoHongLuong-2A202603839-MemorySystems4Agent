# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Vo Hong Luong
- MSSV: 2A202603839
- Link repo: https://github.com/luongvh2510/K5-L3B-Track3-Day18-VoHongLuong-2A202603839-MemorySystems4Agent
- Commit code đã chạy: `f900035` (CP1–CP5 và bonus B1–B3; mọi log trong `lab/results/` được tạo từ code của commit này)
- Môi trường: Python 3.11.18, Ubuntu 26.04.1 LTS (WSL2 trên Windows 11), venv `.venv` ở root repo.
- Cài đặt và chạy (từ root repo, trong WSL). Toàn bộ chạy offline, không cần API key. Có thể copy cả khối để chạy một mạch:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py               # FROZEN OK: 39/39 protected files match.
python lab/tools/test_lab.py -q                # 57 passed (autograder + test cá nhân + test bonus)
python lab/src/benchmark.py                    # hai bảng CP4, khớp lab/results/benchmark.txt
python lab/src/benchmark.py --bonus            # ablation B1/B2, khớp lab/results/bonus-ablation.txt
python lab/tests/student/mutation_check.py     # Killed 8/8 mutations, khớp lab/results/mutation-check.txt
```

Muốn đối chiếu từng byte với log đã nộp: `python lab/src/benchmark.py | cmp - lab/results/benchmark.txt` (tương tự với `--bonus`). Live mode (B3) là tùy chọn, cần key riêng; cách chạy ở mục B3.

## Thiết kế CP1–CP3

### Ba lớp memory

| Lớp | Nơi lưu | Vòng đời | Vai trò |
|---|---|---|---|
| Short-term (recent messages) | `CompactMemoryManager.state[thread_id]["messages"]` | Trong một thread, trên RAM | Giữ nguyên văn `keep_messages` tin gần nhất để xử lý follow-up |
| Compact summary | `CompactMemoryManager.state[thread_id]["summary"]` | Trong một thread, trên RAM | Thay phần lịch sử cũ bằng fact + gist ngắn, giảm prompt load ở thread dài |
| Persistent profile | `UserProfileStore`, file `<state>/profiles/<user>/User.md` | Bền vững trên đĩa, qua instance/thread mới | Fact ổn định của từng user: tên, nơi ở, nghề, style, sở thích... |

Summary khác persistent memory: summary chỉ sống trong thread và mất khi thread kết thúc, còn `User.md` được đọc lại khi tạo agent mới hoặc mở thread mới.

### CP1 — `lab/src/memory_store.py`

**Estimator (`estimate_tokens`).** Chuẩn hóa NFC và gộp khoảng trắng bằng `normalize_text`, sau đó tính `max(1, ceil(len/4))`. Chuỗi rỗng hoặc chỉ có khoảng trắng trả 0. Cùng một chuỗi luôn cho cùng một số nguyên. Cả Baseline, Advanced, compact và benchmark đều gọi hàm này, nên mọi so sánh token dùng chung một thước đo. Đây chỉ là ước lượng ký tự/4, không phải số token tính tiền của API. Tiếng Việt có dấu thường tốn nhiều token thật hơn mức ước lượng này.

**Hồ sơ `User.md` và bảo vệ đường dẫn (`UserProfileStore`).**

- `path_for`: user id an toàn (khớp `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` và không chứa `__`) được dùng nguyên văn làm tên thư mục. Id khác (`../../outside`, `..\outside`, `C:/outside`, id có dấu như `Lương`) được slugify về ASCII rồi gắn `__<sha256[:12]>` của id gốc. Ví dụ `a/b` thành `a-b__c14cddc033f6`, còn `a_b` giữ nguyên. Vì vậy hai id khác nhau không bao giờ dùng chung file. Sau cùng hàm `resolve()` đường dẫn và kiểm tra `is_relative_to(root)` như một lớp phòng thủ thứ hai.
- `read_text` trả `""` nếu user chưa có file. `write_text` tạo thư mục và ghi với `newline=""`, để Windows không tự đổi `\n` thành `\r\n` và `file_size` đúng bằng số byte UTF-8.
- `edit_text` chỉ thay đúng **một** lần xuất hiện (`str.replace(..., 1)`). Hàm trả `False` nếu chuỗi tìm rỗng hoặc không có trong file.
- Helper cho CP3: `facts()` parse hồ sơ thành dict. `upsert_facts()` gộp fact mới và **chỉ ghi đĩa khi nội dung đổi**, nên memory growth phản ánh fact mới thật sự chứ không phải số lần ghi.

Định dạng hồ sơ là markdown dễ đọc và dễ parse lại:

```markdown
# User.md

## Stable facts
- name (Tên): DũngCT
- location (Nơi ở hiện tại): Huế
- profession (Nghề nghiệp hiện tại): MLOps engineer
- response_style (Style trả lời mong muốn): ngắn gọn; 3 bullet; có ví dụ thực chiến
```

**Trích fact (`extract_profile_updates`).** Hàm tách fact theo `PROFILE_FIELDS` và chạy theo các bước:

1. Tách câu bằng `split_sentences`. **Bỏ câu hỏi**, tức câu kết thúc bằng `?` hoặc bằng mẫu hỏi như "là gì", "ở đâu", "có … không". Ví dụ "Bạn thử nhớ lại xem đồ uống yêu thích của mình là gì." bị bỏ, nên không lưu nhầm đồ uống thành "gì".
2. Tách câu thành mệnh đề theo `,` `;` `:` và các liên từ "nhưng / chứ / mà / dù / mặc dù / tuy".
3. Bỏ mệnh đề **phủ định** (không, chẳng, chưa, đừng), **điều kiện** (mở đầu bằng "nếu", "giả sử") và **nhiễu/quá khứ** ("đùa", "chỉ là nơi", "đi họp", "bay ra", "công tác", "lúc đầu", "trước đó", "ví dụ cũ", ...).
4. Từng field có quy tắc riêng:
   - *name*: lấy cụm từ viết hoa đứng sau "mình/tôi tên là", "tên mình là", "gọi mình là".
   - *location*: chỉ nhận địa danh từ `find_known_locations`, cần có cue "ở / sống / tại / chuyển / sang / là" trong khoảng 30 ký tự phía trước. Bỏ địa danh đứng sau "từ" ("từ Huế sang Đà Nẵng" → Đà Nẵng) và mệnh đề có chữ "quê".
   - *profession*: mệnh đề phải có cue "làm / nghề / là / sang". Nhận chức danh tiếng Anh (`… engineer/manager/developer…`) hoặc chức danh tiếng Việt đứng ngay sau cue.
   - *favorite_drink / favorite_food / pet*: bắt theo mẫu "đồ uống yêu thích là …", "món ăn yêu thích là …", "nuôi một bé X tên Y".
   - *response_style*: chỉ xét câu nói về cách trả lời ("trả lời", "giải thích", "style"...). Trong câu đó, map từ khóa về trait chuẩn: ngắn gọn, `N bullet`, có ví dụ thực tế/thực chiến, so sánh trade-off, có cấu trúc, rõ ý, có số liệu minh họa.
   - *interests*: lấy phần sau "thích / quan tâm đến / đang học / ôn lại". Chỉ giữ mục có thuật ngữ viết hoa hoặc viết tắt (Python, AI, RAG, MLOps), bỏ đồ uống, bỏ phần sau "không thích".

**Xử lý correction.** Trong một câu, mệnh đề khẳng định cuối cùng được lấy. Khi lưu (`merge_profile_facts`), field đơn được **ghi đè** nên giá trị mới thay giá trị cũ, và hồ sơ không giữ song song hai giá trị. Field danh sách (`interests`, `response_style`) được gộp và bỏ trùng. Mục được nhắc lại chuyển xuống cuối danh sách, và hồ sơ chỉ giữ 8 mục được nhắc gần nhất, để `User.md` không phình vô hạn.

Các quy tắc trên được kiểm bởi test và benchmark có log trong `lab/results/`:

| Input | Kết quả mong đợi | Bằng chứng |
|---|---|---|
| Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế. | nơi ở = Huế | autograder `test_correction_questions_and_noise` (`pytest-core.txt`) |
| Hà Nội chỉ là nơi đi họp, mình không sống ở đó. | không ghi Hà Nội | autograder `test_correction_questions_and_noise` |
| Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer. | nghề = backend engineer | autograder `test_correction_questions_and_noise` |
| Mình có sống ở Đà Nẵng không? | không tạo fact (câu hỏi) | autograder `test_extraction_ignores_questions_and_keeps_stable_fact`, `test_correction_questions_and_noise` |
| Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer. | nghề = MLOps engineer | `benchmark.txt`: Standard Advanced recall 1.000, gồm 2 câu hỏi nghề hiện tại ở conv-06 |
| Lúc đầu mình nói hiện ở Huế, nhưng thực ra … đang làm việc ở Đà Nẵng… (stress) | nơi ở = Đà Nẵng | `benchmark.txt`: Stress Advanced recall 1.000, gồm 2 câu hỏi nơi ở hiện tại |
| Quê tôi ở Huế nhưng tôi đang sống ở Sài Gòn. *(ngoài dataset)* | nơi ở = Sài Gòn | `test_extraction_out_of_dataset_cases` (`pytest-student.txt`) |
| Tôi không thích Java, tôi thích Rust và Go. *(ngoài dataset)* | `interests=Rust; Go` | `test_extraction_out_of_dataset_cases` |

Trên toàn bộ suite Standard (101 lượt, 14 câu recall), Advanced đạt recall **1.000** và hồ sơ tăng **607 byte** (`benchmark.txt`). Các câu recall cần đủ tên, nơi ở mới, nghề mới, đồ uống, món ăn, thú cưng, style "ngắn gọn" và interests "Python"/"AI", nên recall 1.000 cho thấy hồ sơ chứa đủ các fact này ở giá trị hiện tại. Với Stress: recall **1.000** cho tên "DũngCT Stress", "MLOps engineer", "Đà Nẵng" và "3 bullet".

**Compact memory (`CompactMemoryManager`, `summarize_messages`).**

- `append` thêm message vào thread (tạo state nếu chưa có). Compact chỉ khi **cả hai** điều kiện đúng: (1) còn message cũ ngoài phần recent (`len(messages) > keep_messages`), và (2) `estimate_tokens(summary) + Σ estimate_tokens(message)` vượt `threshold_tokens`. Counter chỉ tăng khi thực sự có lịch sử cũ được nén. `threshold_tokens` là ngưỡng kích hoạt, không phải trần. Nếu chỉ riêng phần recent đã vượt ngưỡng thì vẫn giữ nguyên phần đó.
- Khi compact, các message cũ ngoài `keep_messages` tin gần nhất được chuyển vào summary, còn phần recent được giữ **chính xác**.
- Summary có hai phần:
  - `Facts:` là fact trích từ message user bằng cùng extractor với `User.md`, gộp qua mọi lần compact. Nhờ vậy tên nói ở đầu thread vẫn còn sau nhiều lần compact.
  - `Earlier:` là gist (câu đầu, tối đa ~80 ký tự) của tối đa 6 message user gần nhất.
- Ngân sách summary bằng khoảng ½ `threshold_tokens`. Khi vượt, gist cũ nhất bị bỏ trước, còn `Facts` luôn được giữ. Vì không chép nguyên văn lịch sử, summary ngắn hơn hẳn phần bị thay thế.
- State lưu theo `thread_id`: mỗi thread có `messages`, `summary`, `compactions` riêng. `context()` trả bản sao, và thread chưa có lượt nào trả `{"messages": [], "summary": "", "compactions": 0}`.

Hiệu quả compact trên suite Stress (`benchmark.txt`, ngưỡng mặc định 600 / keep 4):

- Advanced compact **12 lần**.
- Tổng prompt **9034** token, so với **22108** của Baseline (giảm khoảng 59%).
- Recall vẫn **1.000**.

Trong `test_compact_trigger` (`pytest-student.txt`): sau ≥ 2 lần compact, summary vẫn ngắn hơn phần lịch sử bị thay và vẫn giữ tên, nơi ở nói ở lượt 1.

**Bằng chứng CP1.** `python lab/tools/test_lab.py lab/tests/autograder -m cp1 -q` cho kết quả `11 passed`. `python lab/tools/check_frozen.py` cho kết quả `FROZEN OK: 39/39 protected files match.` Log đầy đủ của toàn bộ autograder nằm ở `lab/results/pytest-core.txt`.

### CP2 — Baseline (`lab/src/agent_baseline.py`)

**Tách thread.** `BaselineAgent.sessions` là dict `thread_id → SessionState(messages, token_usage, prompt_tokens_processed)`. `reply(user_id, thread_id, message)` chỉ tra lịch sử theo `thread_id`. `user_id` không được dùng để tìm lịch sử, nên cùng một user mở thread mới thì Baseline bắt đầu trống. Baseline không tạo `UserProfileStore` và không ghi `User.md`. `memory_file_size` luôn trả 0, `compaction_count` luôn trả 0.

**Một lượt offline (`_reply_offline`).**

1. Append message user vào session.
2. Đo prompt của lượt: `Σ estimate_tokens(m)` trên **toàn bộ** lịch sử thread, gồm cả message user hiện tại đúng một lần. Offline không có system prompt.
3. "Hiểu" lịch sử: chạy `extract_profile_updates` của CP1 trên các message user **trong chính thread này** rồi gộp bằng `merge_profile_facts`.
4. Sinh response bằng `compose_offline_reply`, sau đó append response vào session.
5. Cập nhật counter: `token_usage += estimate_tokens(user) + estimate_tokens(response)` và `prompt_tokens_processed += prompt của lượt`.

Thread chưa có lượt nào trả 0 cho cả hai counter.

**Trả lời offline dùng chung với Advanced (`compose_offline_reply`, `requested_fields`).** Hàm này deterministic, dựa trên từ khóa trong câu hỏi:

- Một message được coi là yêu cầu khi nó là câu hỏi (`is_question`) hoặc chứa "nhắc lại / nhớ lại / tóm tắt / cho mình biết". Khi đó hàm tìm field được hỏi theo từ khóa: "tên" → name, "ở đâu / nơi ở / sống / còn ở" → location, "nghề / làm gì" → profession, "style / kiểu trả lời" → response_style, "đồ uống" → drink, "món ăn" → food, "nuôi" → pet, "quan tâm" → interests. "Là ai" kéo theo tên, nghề và mối quan tâm.
- Câu trả lời liệt kê mỗi field một bullet, **chỉ dùng giá trị hiện tại** và không lặp lại câu hỏi. Ví dụ hỏi "Nếu ai đó nhắc Huế, Hà Nội hay product manager, …" thì câu trả lời không chứa lại Huế, Hà Nội hay product manager.
- Field chưa biết được trả lời "chưa có thông tin trong cuộc trò chuyện này". Câu khẳng định được xác nhận ngắn kèm các fact vừa trích được.

Lý do dùng chung extractor và composer cho cả hai agent: benchmark khi đó chỉ đo khác biệt về **kiến trúc memory** (lịch sử thread so với `User.md` + summary + recent), không lẫn với khác biệt về cách hiểu câu hay cách trả lời.

**Chi phí.** Baseline gửi lại toàn bộ lịch sử ở mọi lượt, nên prompt của lượt thứ *n* xấp xỉ tổng *n* lượt trước, và tổng prompt của thread tăng gần bậc hai theo số lượt. Đây là đối chứng cho compact memory của Advanced.

**Kiểm tra.**

- Autograder `test_baseline_same_thread_and_fresh_thread` (`pytest-core.txt`): cùng thread nhớ "Lan Anh", thread mới cùng user thì không, và không có `User.md`.
- `test_cross_session_recall` (`pytest-student.txt`), ca ngoài dataset: Baseline nhớ "Trần Minh Khoa" trong cùng thread, quên ở thread mới, kích thước hồ sơ bằng 0.
- `benchmark.txt`: Baseline đạt recall 0.000 ở cả hai suite vì mỗi câu recall nằm trong thread mới.
- `python lab/tools/test_lab.py lab/tests/autograder -m "cp1 or cp2" -q` → `13 passed`.

**Giới hạn.** Nhận field bằng từ khóa nên câu hỏi diễn đạt lạ có thể không khớp field nào, ví dụ "bạn còn nhớ thức ăn mình mê nhất không?" dùng "thức ăn" thay vì "món ăn". Baseline trích lại fact trên toàn lịch sử ở mỗi lượt, tốn O(n²) thời gian CPU. Mức này chấp nhận được với dataset nhỏ, và nó không ảnh hưởng tới token ước lượng.

### CP3 — Advanced (`lab/src/agent_advanced.py`)

**Ba lớp memory trong agent.** Agent giữ ba thành phần:

- `profile_store`: `UserProfileStore` trỏ tới `<state_dir>/profiles`.
- `compact_memory`: `CompactMemoryManager`, lấy `threshold_tokens` và `keep_messages` từ `LabConfig`.
- Hai dict counter theo thread: `thread_tokens` và `thread_prompt_tokens`.

Agent không giữ fact nào trên RAM. Mỗi lần trả lời, agent đọc lại `User.md` từ đĩa, nên một instance mới cũng thấy đúng hồ sơ.

**Một lượt (`_reply_offline`), đúng thứ tự đề yêu cầu.**

1. `extract_profile_updates(message)` trích fact ổn định. Câu hỏi, mệnh đề phủ định và nhiễu bị bỏ (xem CP1).
2. `profile_store.upsert_facts(user_id, updates)` ghi vào `User.md`. Field đơn được ghi đè, nên correction thay giá trị cũ. File chỉ được ghi khi nội dung đổi.
3. `compact_memory.append(key, "user", message)`. Bước này có thể kích hoạt compact.
4. `_estimate_prompt_context_tokens` đo prompt của lượt bằng `estimate_tokens(User.md) + estimate_tokens(summary) + Σ estimate_tokens(recent messages)`. Message user hiện tại nằm trong phần recent nên được tính đúng một lần.
5. `_offline_response` đọc `profile_store.facts(user_id)` rồi gọi `compose_offline_reply(..., "trong hồ sơ")`. Đây là cùng composer với Baseline.
6. Append response vào compact memory. Cộng `token_usage += est(user) + est(response)` và `prompt_tokens += prompt của lượt`.

**Tách user và thread.** Compact memory được khóa theo `f"{len(user_id)}:{user_id}|{thread_id}"`. Tiền tố độ dài giúp khóa không mơ hồ kể cả khi id chứa ký tự `|`. Vì vậy hai user dùng trùng tên thread (ví dụ cùng là `"fresh"`) không thấy lịch sử của nhau. Interface công khai `token_usage`, `prompt_token_usage` và `compaction_count` chỉ nhận `thread_id`, nên agent cộng gộp trên mọi user của thread đó, thông qua map `_thread_keys: thread_id → {khóa}`. Hồ sơ tách theo user nhờ `UserProfileStore.path_for` của CP1.

**Vì sao correction không "làm đẹp" recall.** Câu trả lời chỉ in **giá trị hiện tại** của từng field được hỏi. Hồ sơ không có lịch sử giá trị cũ, và câu trả lời không lặp lại câu hỏi. Ví dụ trong test `test_correction_questions_and_noise`, sau 5 lượt (Đà Nẵng → Huế, câu đi họp ở Hà Nội, câu đùa product manager, câu hỏi "có sống ở Đà Nẵng không?"), thread mới trả lời `- Nơi ở hiện tại: Huế / - Nghề nghiệp hiện tại: backend engineer`. Câu trả lời không chứa Đà Nẵng, Hà Nội hay product manager.

**Kiểm tra.**

- `python lab/tools/test_lab.py lab/tests/autograder -m "cp1 or cp2 or cp3" -q` → `19 passed`. Các test này gồm đọc lại sau khi tạo instance mới, correction/nhiễu, tách user, prompt có tính profile, đếm token, và compact giảm prompt load so với Baseline trên thread 36 lượt.
- Theo giao thức CP4 (`benchmark.txt`): mỗi câu recall được hỏi ở một thread mới. Advanced đạt recall **1.000** trên cả 14 câu của Standard và 3 câu của Stress, với **12** lần compact ở Stress. Baseline đạt **0.000** ở cả hai suite.

**Giới hạn.**

- Response deterministic theo mẫu bullet, không phải câu trả lời tự nhiên của LLM.
- Agent chỉ trả lời được các field trong `PROFILE_FIELDS`. Nội dung của summary (gist các tin tức trong stress test) có tính vào prompt nhưng không được dùng để trả lời câu hỏi ngoài hồ sơ.
- Field danh sách (style, interests) in ra toàn bộ, tối đa 8 mục. Câu trả lời đúng nhưng dài hơn cần thiết khi người dùng chỉ hỏi "style ngắn gọn".
- Nếu extractor trích sai một fact, fact sai đó được lưu bền vững và lặp lại ở mọi phiên sau, cho tới khi có correction. Đây là rủi ro của persistent memory mà Baseline không có.

## Hai bảng benchmark CP4

Lệnh: `python lab/src/benchmark.py`, cấu hình mặc định `compact_threshold_tokens=600`, `compact_keep_messages=4`, offline. Log chạy thật: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt).

**Standard benchmark**: 10 conversation, 101 lượt, 14 câu recall.

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3029 | 12463 | 0.000 | 1.50 | 0 | 0 |
| Advanced | 2732 | 24870 | 1.000 | 5.00 | 607 | 0 |

**Long-context stress benchmark**: 1 conversation, 16 lượt, 3 câu recall.

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2787 | 22108 | 0.000 | 1.50 | 0 | 0 |
| Advanced | 2748 | 9034 | 1.000 | 5.00 | 407 | 12 |

### Định nghĩa chỉ số (`lab/src/benchmark.py`)

- **Agent tokens only**: tổng `token_usage(thread)` trên mọi thread của suite (training và recall). Mỗi lượt cộng `estimate_tokens(user) + estimate_tokens(response)`, không cộng lịch sử lặp lại.
- **Prompt tokens processed**: tổng `prompt_token_usage(thread)` trên mọi thread.
  - Baseline: mỗi lượt cộng toàn bộ lịch sử thread.
  - Advanced: mỗi lượt cộng `User.md` + summary + recent messages.
  - Message user hiện tại được tính đúng một lần. Offline không có system prompt.
- **Cross-session recall** (`recall_points`): chuẩn hóa NFC + `casefold()` cho cả câu trả lời và chuỗi kỳ vọng. Câu trả lời chứa đủ mọi chuỗi kỳ vọng được 1, chứa một phần được 0.5, không chứa chuỗi nào được 0. `expected` rỗng được 0. Điểm của suite là trung bình trên các câu recall.
- **Response quality** (`heuristic_quality`), trong khoảng 0–5:

  `Q = 3·coverage + 1·[1 ≤ tokens ≤ 120] + 0.5·[có bullet "- "] + 0.5·[không chứa "chưa có thông tin"/"chưa tìm thấy"]`

  Trong đó `coverage` là tỉ lệ chuỗi kỳ vọng xuất hiện. Câu trả lời rỗng được 0. Đây là heuristic về độ phủ, độ ngắn và cấu trúc, **không phải đánh giá ngữ nghĩa** bằng model. Baseline được 1.50 vì câu trả lời ngắn và không có cấu trúc lỗi, nhưng coverage bằng 0 và câu trả lời có "chưa có thông tin".
- **Memory growth (bytes)**: tổng `memory_file_size(user)` của các user trong suite, sau trừ trước. Baseline luôn bằng 0.
- **Compactions**: tổng `compaction_count(thread)` trên mọi thread của suite, gồm cả thread recall.

### Giao thức

- `run_suite` tạo **agent mới và thư mục state tạm mới** (`tempfile.TemporaryDirectory` + `dataclasses.replace(config, state_dir=...)`) cho từng agent của từng suite. Thư mục tự xóa khi xong, nên lần chạy sau bắt đầu sạch.
- Baseline và Advanced nhận cùng danh sách conversation, theo cùng thứ tự.
- `run_agent_benchmark` chạy từng conversation:
  - Nạp `turns` vào thread `<agent>:<idx>-<id>:train`.
  - **Ngay sau đó** hỏi từng câu recall, mỗi câu một thread mới `<agent>:<idx>-<id>:recall-<k>`.
  - Hồ sơ không bị xóa giữa các conversation của cùng suite.
- Agent chỉ nhận chuỗi `question`. `expected_contains` chỉ được hàm chấm dùng.
- Test spy `test_benchmark_protocol_uses_fresh_recall_and_counts_all_threads` pass: thứ tự gọi đúng, 5 thread khác nhau, cộng đủ token/prompt/compact của mọi thread.
- **Tính lặp lại**: chạy `benchmark.py` hai lần liên tiếp, `cmp` hai output → giống hệt nhau từng byte.

### Đọc kết quả

- **Recall**: Baseline đạt 0 ở cả hai suite. Đó là đúng thiết kế, vì mỗi câu recall nằm trong thread mới và Baseline không có persistent memory. Advanced đạt 1.0 vì đọc lại `User.md`. Ở suite Stress, Advanced còn trả lời đúng nơi ở mới (Đà Nẵng) và bỏ qua nhiễu Huế, Hà Nội, product manager.
- **Hội thoại ngắn (Standard): Advanced tốn prompt gấp khoảng 2 lần Baseline** (24870 so với 12463). Mỗi conversation chỉ khoảng 10 lượt ngắn, nên tổng context chưa bao giờ vượt ngưỡng 600 token. Kết quả là compact không lần nào kích hoạt (0 compactions), và Advanced gửi gần như toàn bộ lịch sử giống Baseline, **cộng thêm** `User.md` ở mọi lượt. Khi hồ sơ lớn dần (cuối suite khoảng 600 byte UTF-8, tức khoảng 130 token theo estimator), mỗi lượt tốn thêm chừng đó token. Với hội thoại ngắn, persistent memory là chi phí cố định đổi lấy recall chéo phiên.
- **Hội thoại dài (Stress): Advanced giảm prompt khoảng 59%** (9034 so với 22108). Các lượt user dài khoảng 150 token, nên thread vượt ngưỡng rất nhanh và compact chạy 12 lần. Prompt của Advanced bị chặn quanh mức hồ sơ + summary (≤ 300 token) + 4 message gần nhất. Prompt của Baseline tăng tuyến tính theo từng lượt, nên tổng tăng gần bậc hai.
- **Agent tokens only** gần như ngang nhau, vì hai agent nhận cùng input. Baseline nhỉnh hơn ở suite Standard vì câu xác nhận "Đã ghi nhận trong cuộc trò chuyện này: …" dài hơn "Đã ghi nhận trong hồ sơ: …".
- **Memory growth**: hồ sơ Standard tăng 607 byte sau 101 lượt và chỉ ghi khi fact đổi. Mức tăng bị chặn bởi số field cố định và giới hạn 8 mục cho mỗi danh sách. Đây là chi phí thật: hồ sơ được gửi kèm mọi lượt, nên mỗi byte trong hồ sơ cũng là token ở mọi lượt về sau.

### Phạm vi và giới hạn của phép đo

- Token là ước lượng `ceil(ký tự/4)`, không phải hóa đơn API. Tokenizer thật đếm tiếng Việt có dấu khác, và chưa tính system prompt hay tool schema của live mode.
- Recall so khớp chuỗi con nên chỉ chứng minh chuỗi đúng **có mặt**, không chứng minh câu trả lời đúng nghĩa. Ví dụ "không phải Huế" vẫn khớp "Huế". Vì vậy test correction của đề kiểm tra thêm các giá trị **không được** xuất hiện.
- Quality là heuristic tự định nghĩa. Nó thưởng cho định dạng bullet mà composer offline luôn sinh, nên Advanced đạt 5.00 một phần là do cách chấm.
- Dataset nhỏ, chỉ có một user cho mỗi suite, và được chạy với cùng extractor đã được tinh chỉnh khi đọc dataset này. Kết quả trên hội thoại thật có thể thấp hơn.

## Phân tích và test CP5

### Phân tích

- **Recall qua instance mới.** Advanced không giữ fact trong RAM: `_offline_response` đọc `User.md` từ đĩa ở mỗi lượt. Một `AdvancedAgent` mới, cùng `state_dir`, hỏi ở thread chưa từng dùng, vẫn trả lời đúng tên, nơi ở và nghề. Test `test_cross_session_recall` và autograder `test_advanced_recalls_after_instance_restart` kiểm tra đúng điều này. Baseline cũng nhận `user_id` nhưng chỉ tra lịch sử theo `thread_id`, nên ở thread mới nó trả lời "chưa có thông tin".
- **Vì sao Advanced tốn token hơn ở hội thoại ngắn.** Ở suite Standard, prompt của Advanced là 24870, gấp khoảng 2 lần Baseline (12463). Hội thoại ngắn chưa chạm ngưỡng compact, nên Advanced gửi lịch sử y như Baseline và cộng thêm `User.md` ở mọi lượt. Persistent memory là chi phí cố định cho mỗi lượt, đổi lấy recall chéo phiên (0 → 1.0).
- **Compact thay đổi prompt load ở thread dài.** Ở suite Stress, prompt của Advanced là 9034, ít hơn Baseline (22108) khoảng 59%, với 12 lần compact. Prompt mỗi lượt của Advanced bị chặn bởi hồ sơ + summary (≤ ½ ngưỡng) + `keep_messages` tin gần nhất. Prompt mỗi lượt của Baseline tăng theo độ dài thread. Trong test cá nhân với thread 26 lượt, prompt lượt cuối của Advanced nhỏ hơn ⅓ của Baseline.
- **Memory growth.** Hồ sơ tăng 607 byte sau 101 lượt (Standard) và 407 byte (Stress). Hồ sơ chỉ ghi khi fact đổi, số field cố định, mỗi danh sách tối đa 8 mục. Hồ sơ đi kèm mọi lượt, nên tăng trưởng của file kéo theo tăng prompt. Nếu không có giới hạn, hồ sơ sẽ thành nguồn tốn token chính.
- **Fact sai.** Nếu extractor trích sai, fact sai được lưu **bền vững** và lặp lại ở mọi phiên sau, cho tới khi có correction. Baseline không có rủi ro này. Bốn lỗi extractor tìm được ở CP1 (ví dụ `profession=sinh viên học được`) đều thuộc loại này.
- **Summary mất thông tin.** Summary chỉ giữ fact (theo `PROFILE_FIELDS`) và gist câu đầu (~80 ký tự) của tối đa 6 tin. Chi tiết giữa đoạn, như các con số Mach 1.1 hay xác suất El Niño 80% của stress test, bị mất sau compact. Agent offline cũng không trả lời câu hỏi về nội dung đó.
- **Giới hạn so khớp chuỗi.** Recall chỉ kiểm tra chuỗi kỳ vọng **có mặt**. Câu "không phải Huế" vẫn khớp "Huế", và câu liệt kê cả giá trị cũ lẫn mới vẫn đạt 1.0. Vì vậy các test correction kiểm tra thêm danh sách giá trị **không được** xuất hiện.

### Test cá nhân (`lab/tests/student/test_agents.py`)

`make_config(tmp_path)` dùng `load_config` rồi `dataclasses.replace`: `state_dir` đặt trong `tmp_path`, `compact_threshold_tokens=80`, `compact_keep_messages=2`, để compact kích hoạt nhanh. Mọi ca dùng tên, địa danh và nghề **ngoài dataset**: Trần Minh Khoa, Cần Thơ → Hải Phòng, Đà Lạt (đi công tác), data engineer, product designer (đùa), Thu Mai / Vũng Tàu, Phạm Gia Huy.

| Test | Kiểm tra |
|---|---|
| `test_user_markdown_read_write_edit` | Đọc user chưa có file trả `""` và size 0. Ghi rồi đọc lại đúng nội dung, size bằng số byte UTF-8. `edit_text` thay **đúng một** lần xuất hiện, và trả `False` khi không tìm thấy (file không đổi). `upsert_facts` ghi đè nơi ở cũ và file không còn chứa "Cần Thơ". Ghi lại cùng fact thì không ghi đĩa. `a/b` và `a_b` dùng hai file khác nhau. `../../etc/passwd`, `..`, `C:\Windows`, `Lương` đều nằm trong root. Instance store mới đọc lại được. |
| `test_compact_trigger` | Thread ngắn: 0 compaction, summary rỗng. Thread 13 tin dài: ≥ 2 compaction, `context()["compactions"]` khớp counter, 2 tin cuối giữ **nguyên văn**, summary ngắn hơn phần bị thay. Tên và nơi ở ở **lượt 1** vẫn còn sau nhiều lần compact. Thread khác không bị ảnh hưởng. Thread chưa có lượt nào trả trạng thái rỗng. |
| `test_cross_session_recall` | Sau correction Cần Thơ → Hải Phòng, nhiễu "Đà Lạt chỉ là nơi đi công tác", câu đùa product designer và một câu hỏi "có sống ở Cần Thơ không?": instance **mới**, thread **mới** trả lời đủ tên, Hải Phòng, data engineer, và **không** chứa Cần Thơ, Đà Lạt, product designer hay dữ liệu của user khác. User thứ hai (Thu Mai) không lẫn với user đầu. Baseline nhớ trong cùng thread nhưng quên ở thread mới, size hồ sơ bằng 0. |
| `test_compact_reduces_prompt_load_on_long_thread` | Thread 26 lượt dài: Advanced có compaction > 0, tổng prompt `0 < Advanced < Baseline`, prompt lượt cuối của Advanced `< ⅓` Baseline. `token_usage` vẫn ≥ tổng token input (compact không được "giấu" token). Thread mới vẫn nhớ tên và nơi ở nói ở lượt 1, nghĩa là giảm prompt mà không cắt cụt fact. |
| `test_extraction_out_of_dataset_cases` *(thêm)* | Câu hỏi có "?" và câu hỏi dạng "… là gì." đều bị bỏ. "Quê tôi ở Huế nhưng … sống ở Sài Gòn" → Sài Gòn. "đến từ Hà Nội" không phải nơi ở. Mệnh đề "Nếu …" bị bỏ. Câu đùa không thành nghề. "không thích Java, … thích Rust và Go" → `Rust; Go`. "Em là giáo viên" → giáo viên. |

**Bằng chứng test bắt được hành vi sai (mutation testing).**

- Script: `python lab/tests/student/mutation_check.py`. Log: `lab/results/mutation-check.txt`.
- Script chép repo ra thư mục tạm, cài từng lỗi vào **bản sao** của `lab/src/` (thay mọi chỗ khớp mẫu), rồi chạy `lab/tests/student/test_agents.py`. Repo thật không bị sửa.
- Kết quả: **Killed 8/8**. Mỗi lỗi bị ít nhất một test phát hiện:

| Lỗi cài vào | Test fail |
|---|---|
| M1 correction không ghi đè (`setdefault`) | read_write_edit, cross_session_recall |
| M2 compact không kế thừa fact của summary cũ | compact_trigger |
| M3 bỏ qua phủ định/nhiễu/điều kiện | extraction_out_of_dataset_cases |
| M4 compact không bao giờ chạy | compact_trigger, compact_reduces_prompt_load |
| M5 Baseline dùng chung lịch sử mọi thread | cross_session_recall, compact_reduces_prompt_load |
| M6 không sanitize user id | read_write_edit |
| M7 `edit_text` thay mọi lần xuất hiện | read_write_edit |
| M8 Advanced trả lời không đọc `User.md` | cross_session_recall, compact_reduces_prompt_load |

Với M3, `test_cross_session_recall` vẫn pass: mệnh đề khẳng định cuối ("giờ tôi chuyển ra sống ở Hải Phòng") vẫn thắng nên kết quả trùng hợp đúng. Vì vậy cần thêm test extractor riêng để bắt lỗi này.

**Log chạy thật** (Python 3.11.18, WSL Ubuntu):

- `lab/results/pytest-core.txt`: `27 passed`.
- `lab/results/pytest-student.txt`: `10 passed`, gồm 5 test bắt buộc trong `test_agents.py` và 5 test bonus trong `test_bonus.py`.
- `lab/results/benchmark.txt`: hai bảng ở mục CP4. Chạy lại sau CP5, `cmp` cho thấy output giống hệt.
- `lab/results/mutation-check.txt`: `Killed 8/8 mutations`.
- `python lab/tools/test_lab.py -q`: `57 passed`, gồm cả test bonus.
- `python lab/tools/check_frozen.py`: `FROZEN OK: 39/39 protected files match.`

### Lỗi tìm được trong CP1 và cách sửa

Test `cp1` đã pass ngay từ bản đầu, nhưng khi chạy extractor trên toàn bộ dataset thì phát hiện bốn lỗi mà test cố định không bắt được:

1. **Chức danh dính từ đứng trước.** "giờ chuyển sang MLOps engineer" trích ra `sang MLOps engineer`, vì "sang" là từ ASCII nên regex tính nó vào chức danh. Sửa: bỏ các từ tiếng Việt không dấu ở đầu chức danh (`sang, cho, con, …`) và thêm `(?<!\w)` để regex không khớp từ giữa chữ "làm".
2. **Bắt nhầm nghề.** "đây là phần sinh viên học được" bị lưu thành `profession=sinh viên học được`. Sửa: chức danh tiếng Việt phải đứng **ngay sau** cue "làm/là/sang/nghề", và chỉ "kỹ sư" / "nhân viên" được lấy thêm chuyên ngành phía sau.
3. **Preference bị đẩy khỏi danh sách.** Phiên bản đầu giữ thứ tự xuất hiện lần đầu rồi cắt 8 mục mới nhất, nên "ngắn gọn", mục được nói sớm nhất nhưng nhắc lại nhiều lần, có thể bị loại. Sửa: mục được nhắc lại chuyển xuống cuối danh sách, theo kiểu LRU.
4. **Phủ định chặn cả câu.** "Mình không thích Java, mình thích Rust và Go." trả về rỗng vì chỉ xét cue "thích" đầu tiên. Sửa: duyệt từng cue và kiểm tra phủ định riêng cho từng cue.

Kiểm lại: các ca ngoài dataset tương ứng (chức danh sau "sang", phủ định từng cue, chức danh tiếng Việt đứng sau cue) được giữ thành assertion trong `test_extraction_out_of_dataset_cases` (`pytest-student.txt`). Autograder `-m cp1` vẫn pass (`pytest-core.txt`). Recall 1.000 của `benchmark.txt` xác nhận nghề hiện tại là "MLOps engineer", không phải "sang MLOps engineer" hay "sinh viên học được".

### Giới hạn của CP1

- Extractor là heuristic regex/từ khóa. Nó chỉ nhận địa danh có trong `KNOWN_LOCATIONS` và chức danh trong danh sách đã liệt kê. Interests chỉ nhận thuật ngữ viết hoa nên bỏ sót sở thích viết thường như "markdown" hay "lo-fi".
- Cue "ở" khiến nơi làm việc cũng có thể bị coi là nơi ở ("làm kỹ sư cho công ty ở Hà Nội").
- Style là tập trait đã chuẩn hóa. Hồ sơ chưa xử lý trường hợp người dùng bỏ một preference ("không cần bullet nữa").
- Summary dạng gist câu đầu có thể mất chi tiết nằm giữa đoạn văn dài, ví dụ các con số trong tin tức của stress test.

## Bonus và tự đánh giá

Bonus được tách khỏi phần bắt buộc. Output mặc định của `python lab/src/benchmark.py` **không đổi** khi có bonus: mình kiểm bằng `diff` với `lab/results/benchmark.txt`. Ở cấu hình mặc định (ngưỡng 0.7, decay tắt), không fact nào của dataset bị loại. Log riêng:

- `lab/results/bonus-ablation.txt`: `python lab/src/benchmark.py --bonus`, offline, deterministic. Chạy lại cho output giống hệt (`cmp`).
- Test: `lab/tests/student/test_bonus.py`, gồm 5 test, có trong `lab/results/pytest-student.txt`.

### B1 — Confidence threshold

**Thiết kế.**

- `extract_profile_candidates(message)` trả về các `FactCandidate(key, value, confidence, sentence)`. `extract_profile_updates(message, min_confidence=0.0)` chỉ giữ ứng viên có `confidence ≥ min_confidence`. Giá trị mặc định 0 giữ đúng hành vi cũ cho summary.
- `AdvancedAgent.min_confidence` lấy `LabConfig.confidence_threshold`, tức `PROFILE_CONFIDENCE_THRESHOLD`, mặc định 0.7.
- Confidence gốc theo loại bằng chứng:

| Loại fact | Confidence gốc |
|---|---:|
| Tên (mẫu "tên là") | 0.95 |
| Đồ uống / món ăn / thú cưng (mẫu tường minh) | 0.9 |
| Nơi ở có cue mạnh ("sống / đang ở / hiện ở / chuyển / giờ") | 0.9 |
| Nghề | 0.85 |
| Style | 0.8 |
| Nơi ở chỉ có "ở / tại" | 0.75 |
| Interests | 0.75 |

- Câu **rào đón hoặc nói về dự định** ("có lẽ", "hình như", "chắc là", "dự định", "sắp", "sẽ chuyển", "đang cân nhắc", …) bị nhân ×0.5.

**Đối chứng trước/sau** (`test_b1_threshold_before_after_on_agent`, ca ngoài dataset). Hội thoại: "Tôi đang sống ở Huế." rồi "Có lẽ tháng sau tôi sẽ chuyển ra sống ở Hà Nội."

- Ngưỡng 0: hồ sơ bị ghi đè thành **Hà Nội**, một dự định chưa xảy ra. Đây là fact sai.
- Ngưỡng 0.7: hồ sơ giữ **Huế**. Câu "Hình như tôi sắp làm product manager." cũng không tạo nghề.

**Ablation trên dataset** (`bonus-ablation.txt`):

| Suite | Ngưỡng | Recall | Prompt tokens | Memory (B) |
|---|---:|---:|---:|---:|
| Standard | 0.0 / 0.7 | 1.000 | 24870 | 607 |
| Standard | 0.8 | 0.929 | 22357 | 510 |
| Standard | 0.95 | 0.214 | 13303 | 50 |
| Stress | 0.0 / 0.7 | 1.000 | 9034 | 407 |
| Stress | 0.8 | 1.000 | 8826 | 332 |
| Stress | 0.95 | 0.333 | 7669 | 57 |

**Lợi ích và rủi ro.**

- Ngưỡng 0.7 chặn được fact dự định hoặc mơ hồ mà không làm mất fact nào của dataset.
- Ngưỡng 0.8 bắt đầu bỏ nơi ở chỉ có cue "ở" (ví dụ "Mình ở Đà Nẵng") và interests, nên recall Standard giảm còn 0.929.
- Ngưỡng 0.95 chỉ còn giữ tên, recall sập còn 0.214.
- Ngưỡng cao làm hồ sơ nhỏ hơn và prompt rẻ hơn, nhưng đổi bằng việc quên fact đúng.
- Confidence ở đây là điểm heuristic tự gán, **không phải xác suất đã hiệu chỉnh**.

### B2 — Memory decay có kiểm soát

**Thiết kế** (`apply_decay`, `DecayMeta`, `UserProfileStore.upsert_facts(..., decay_ttl_turns=N)`).

- Đồng hồ **logic** là số lượt user đã xử lý, không dùng giờ hệ thống, nên kết quả xác định và test được.
- Mỗi mục của field danh sách (`interests`, `response_style`) lưu `last_seen` và `hits`. Mục bị quên khi `clock − last_seen > TTL × hits`, nghĩa là mục được nhắc nhiều lần sống lâu hơn.
- **Field đơn (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) không bao giờ decay**, chỉ đổi qua correction. Quên một fact đơn còn đúng (ví dụ nơi ở) gây hại hơn nhiều so với tiết kiệm vài byte.
- Metadata ghi trong chính `User.md`, dạng HTML comment (`<!-- seen interests|Python last=4 hits=3 -->`). Nó được tính vào memory growth, nhưng **không** được đưa vào prompt (`prompt_text`) và không bị `parse_profile` đọc thành fact.
- Bật bằng `MEMORY_DECAY_TTL_TURNS=N` hoặc `agent.decay_ttl_turns`. Mặc định tắt.

**Test xác định** (`test_b2_*`), với TTL = 3:

- "Rust" nhắc 1 lần bị quên ở lượt thứ 4 sau đó.
- "Python" nhắc 3 lần sống tới tuổi 9 rồi mới bị quên.
- Tên và nơi ở vẫn còn sau 14 lượt.
- Hai lần chạy cùng input cho hồ sơ và kích thước giống hệt.
- Khi tắt decay, không mục nào bị quên.

**Ablation** (`bonus-ablation.txt`):

| Suite | Decay | Recall | Prompt tokens | Memory (B) |
|---|---|---:|---:|---:|
| Standard | tắt | 1.000 | 24870 | 607 |
| Standard | TTL=40 | 1.000 | 23545 | 817 |
| Standard | TTL=10 | 1.000 | 21366 | 452 |
| Standard | TTL=3 | **0.893** | 19638 | 332 |
| Stress | tắt | 1.000 | 9034 | 407 |
| Stress | TTL=10 | 1.000 | 8974 | 559 |

**Tác động và rủi ro.**

- TTL=10 giảm prompt Standard khoảng 14% mà recall vẫn 1.0, vì các preference cũ, ít nhắc lại, bị dọn khỏi hồ sơ gửi kèm mỗi lượt.
- TTL=3 **quên cả fact còn đúng**: các trait style hoặc interests mà người dùng không nhắc lại trong vài lượt bị xóa, nên recall giảm còn 0.893. Đây là rủi ro chính của decay. "Lâu không nhắc" không có nghĩa là "không còn đúng".
- Metadata làm **file** lớn hơn: TTL=40 có memory growth 817 B so với 607 B khi tắt. Với hội thoại ngắn hoặc TTL dài, chi phí lưu metadata lớn hơn phần dọn được. Prompt không bị ảnh hưởng vì metadata không được gửi.
- Decay chỉ đáng bật khi hồ sơ thực sự phình to, với TTL đủ dài, và chỉ cho field danh sách.

### B3 — Live mode (OpenRouter)

**Thiết kế.**

- Hai agent bật live khi `not force_offline and config.live_mode`. Điều kiện này cần `LLM_PROVIDER` + credentials trong `.env` và `LAB_FORCE_OFFLINE≠1`.
- `_maybe_build_langchain_agent` trả về `build_chat_model(self.config.model)`, nên cùng code chạy được mọi provider mà `model_provider.py` hỗ trợ.
- **Pipeline memory của Advanced giữ nguyên như offline**: trích fact heuristic, `User.md`, compact. Chỉ bước sinh câu trả lời là dùng LLM, với system prompt gồm quy tắc trả lời, `User.md` (bỏ metadata) và summary, cộng recent messages.
- Baseline live gửi system prompt và toàn bộ lịch sử thread.
- Prompt được đếm bằng **cùng estimator** (có tính system prompt), để so với offline. Input tokens provider báo về được ghi riêng (`provider_input_tokens`).
- Core test và benchmark mặc định luôn dùng `force_offline=True`, nên người chấm không cần API key.
- `test_b3_live_path_uses_memory_layers_and_reports_provider_tokens` kiểm tra luồng live bằng **model giả**, không gọi mạng: system prompt của Advanced chứa hồ sơ, thread mới chỉ gửi `system + human`, provider tokens được cộng, và `force_offline` luôn thắng.

**Cách chạy** (môi trường live riêng, ngoài repo):

```bash
python3 -m venv ~/venvs/day18-live
~/venvs/day18-live/bin/python -m pip install -r lab/config/requirements-live.txt
# điền OPENROUTER_API_KEY trong .env (đã bị .gitignore chặn)
~/venvs/day18-live/bin/python lab/src/benchmark.py --live
```

**Kết quả live.** Lệnh: `~/venvs/day18-live/bin/python lab/src/benchmark.py --live`. Cấu hình: provider `openrouter`, model `openai/gpt-4o-mini`, temperature 0. Log [`lab/results/benchmark-live.txt`](../../lab/results/benchmark-live.txt) chỉ in provider và model. Mình đã quét log và báo cáo, không có key hay chuỗi dạng `sk-…`.

| Suite | Agent | Agent tokens | Prompt tokens (estimator) | Provider input tokens | Recall | Quality | Memory (B) | Compactions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | Baseline live | 3517 | 21951 | 29607 | 0.071 | 1.68 | 0 | 0 |
| Standard | Advanced live | 4139 | 38601 | 50423 | 1.000 | 4.61 | 607 | 1 |
| Stress | Baseline live | 5137 | 40095 | 45331 | 0.000 | 1.50 | 0 | 0 |
| Stress | Advanced live | 4809 | 13926 | 16540 | 1.000 | 4.83 | 407 | 28 |

**So sánh offline và live.**

- **Recall giữ nguyên xu hướng.** Advanced đạt 1.0 ở cả hai suite. Hồ sơ vẫn do extractor heuristic ghi, nên memory growth trùng khớp offline (607 B và 407 B). Model thật chỉ thay phần diễn đạt câu trả lời.
- **Baseline live đạt recall 0.071 ở Standard** (offline là 0), dù không có memory chéo phiên. Nhiều khả năng model lặp lại từ có sẵn trong câu hỏi, ví dụ câu hỏi conv-05 chứa sẵn "DũngCT", nên được điểm một phần. Đây là ví dụ cụ thể cho giới hạn của chấm bằng so khớp chuỗi.
- **Câu trả lời live dài hơn**, nên agent tokens tăng 15–85% so với offline. Thread dài vượt ngưỡng sớm hơn, nên Stress compact 28 lần so với 12 lần khi offline, và Standard có 1 lần compact.
- **Kết luận prompt không đổi khi đổi sang token thật của provider.**
  - Standard: Advanced tốn input gấp khoảng 1.7 lần Baseline (50423 so với 29607), vì hội thoại ngắn mà hồ sơ đi kèm mọi lượt.
  - Stress: Advanced giảm khoảng 64% input token (16540 so với 45331).
- **Số input token provider báo về cao hơn estimator 13–35%** (ví dụ Standard Baseline: 29607 so với 21951), vì `ceil(chars/4)` đánh giá thấp số token của tiếng Việt có dấu. Kết luận so sánh không đổi, vì cả hai agent dùng chung một thước đo.

**Chi phí và rủi ro.**

- Lần chạy gồm 268 lời gọi (115 + 115 + 19 + 19), tổng khoảng **142k input token** theo provider. Với giá `gpt-4o-mini` tại thời điểm chạy, chi phí khoảng vài cent, cộng phần output nhỏ.
- Kết quả live **không deterministic**: phụ thuộc phiên bản model và router của OpenRouter, nên chạy lại có thể lệch điểm quality.
- Hội thoại được gửi tới bên thứ ba (OpenRouter và nhà cung cấp model). Vì vậy chỉ dùng dataset giả lập, không đưa dữ liệu cá nhân thật vào.
- Key đặt trong `.env` (đã bị `.gitignore` chặn) và không được in ra log.
- Core không phụ thuộc live: người chấm chạy offline mà không cần key.

**Tự đánh giá phần bắt buộc** (căn cứ code, log và báo cáo; người chấm quyết định điểm cuối):

| Mã | Tiêu chí | Tối đa | Tự chấm | Căn cứ / còn thiếu |
|---|---|---:|---:|---|
| C1 | Estimator dùng chung | 5 | 5 | `estimate_tokens` dùng cho cả hai agent, compact và benchmark; test `cp1` pass |
| C2 | CRUD hồ sơ, đường dẫn | 10 | 10 | `UserProfileStore` + slug/hash + `is_relative_to`; test CRUD/isolation/path và test cá nhân |
| C3 | Compact có tác dụng | 15 | 15 | Giữ recent nguyên văn, summary có nội dung và kế thừa fact, counter theo thread, giảm prompt 59% ở Stress (`benchmark.txt`); giới hạn gist đã nêu ở mục Phân tích |
| C4 | Baseline và counter | 10 | 10 | Test `cp2`; không tạo `User.md` |
| C5 | Persistent recall | 15 | 15 | Đọc lại sau instance mới; prompt = profile + summary + recent |
| C6 | Correction, nhiễu, tách user | 10 | 10 | Fact mới thay fact cũ; câu hỏi, nơi đi họp/công tác, câu đùa không thành fact; test autograder + ca ngoài dataset; giới hạn heuristic đã nêu |
| C7 | Định nghĩa chỉ số | 10 | 10 | Recall 0/0.5/1, quality 0–5 có công thức, đủ 6 cột, ghi phạm vi phép đo |
| C8 | Giao thức benchmark | 10 | 10 | Test spy pass; state tạm cho từng agent/suite; hai lần chạy giống hệt |
| C9 | Test cá nhân | 5 | 5 | 4 test + 1 test thêm, có mutation testing 8/8 |
| C10 | Báo cáo và bằng chứng | 10 | 10 | Đúng tên file, hai bảng, trade-off ngắn/dài, memory growth, giới hạn heuristic, khai báo AI/nguồn; mọi số liệu đều dẫn tới log trong `lab/results/` |
| | **Tổng bắt buộc** | **100** | **100** | |
| B1 | Confidence threshold | 3 | 3 | Có case thấp/cao, đối chứng trước/sau trên agent, ablation 4 ngưỡng |
| B2 | Memory decay | 3 | 3 | Test đồng hồ logic xác định, ablation TTL, phân tích nguy cơ quên fact đúng |
| B3 | Live mode | 4 | 4 | Code dùng provider config, log OpenRouter đã loại secret, bảng so offline/live, chi phí/rủi ro; core vẫn offline |
| | **Bonus** | **10** | **10** | Tính riêng, không bù phần bắt buộc |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code (Anthropic) hỗ trợ đọc đề, phân tích yêu cầu autograder, gợi ý và viết code CP1–CP5 và bonus B1–B3 (`memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, `test_agents.py`, `test_bonus.py`, `mutation_check.py`), chạy test, benchmark, live benchmark qua OpenRouter, mutation testing, các script thử trong lúc phát triển, và soạn nháp báo cáo. Mọi số liệu trong báo cáo đều lấy từ log trong `lab/results/`. Em đã đọc lại code, chạy toàn bộ test và benchmark trong môi trường WSL của mình, tự kiểm tra từng quy tắc trích fact trên câu của dataset và câu ngoài dataset, và đối chiếu số liệu trong báo cáo với log trong `lab/results/`.
- **Tài liệu:** `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, helper `lab/src/vi_text.py`.
- **Khó khăn:** phân biệt fact hiện tại với correction, câu đùa và nơi đi họp bằng heuristic mà không viết rule khớp đúng câu chữ của dataset; giữ summary ngắn mà không mất fact ở đầu thread khi compact nhiều lần.
