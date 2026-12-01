# GRACE: nén foundation model không train, không nhãn, có chứng nhận

**G**lobal **R**e-linearized **A**llocation with **C**ompensation and **E**mpirical certificates.

Cho một vision foundation model (DINOv3, CLIP, SigLIP2) và một ít ảnh **không nhãn**, GRACE cắt bỏ attention head và nhóm neuron MLP (bỏ hết các đơn vị của một site thì sublayer đó biến mất). Phương pháp không cần train lại. Kết quả là một **model nhỏ thật**, kèm chứng nhận thống kê: P(tỉ lệ quyết định bị đổi so với model gốc ≤ α) ≥ 1 − δ.

## Thuật toán
Ảnh đánh giá được chia ngẫu nhiên thành 4 phần rời nhau: **A** (calibration, không nhãn), **G** (gallery retrieval cố định), **B** (chứng nhận), **C** (báo cáo).

1. **Thống kê calibration** (split A, không nhãn): trung bình theo vị trí token và hiệp phương sai kênh tại input của mọi `attn.proj` và `mlp.fc2`.
2. **Chi phí có tính phần bù**: với mỗi đơn vị u và ảnh i, w[i,u] = ‖J(x_i)(â_u − a_u)‖. Trong đó â_u là dự đoán ridge dạng đóng của đơn vị từ các kênh còn giữ. Chi phí của mọi đơn vị được ước lượng cùng lúc bằng k chiếu ngẫu nhiên của Jacobian (1 forward + k backward).
3. **Knapsack 0-1 chính xác** (HiGHS): mỗi lần bỏ thêm `step` (5%) tham số, sao cho tổng drift² dự đoán (mô hình tổng bình phương: d_i² ≈ Σ_u z_u w[i,u]²), chia cho bình phương "độ chùng" τ_i của ảnh, là nhỏ nhất. τ_i là drift tối đa mà quyết định của ảnh chắc chắn không đổi: margin prototype / 2 và margin gallery / 4 (gallery cũng nén) hoặc / 2 (gallery giữ nguyên); `--objective both` lấy min của hai. `--cvar_alpha` thay trung bình bằng CVaR.
4. **Tái tuyến tính hóa + tái hiệu chỉnh**: sau mỗi stage, ghi lại μ và Σ trên **model đã cắt** (activation thật mà mạng đã cắt sinh ra, với phần bù của các layer phía trước đang bật), tính lại Θ, rồi tính lại chi phí tại model đó. Kết quả là một chuỗi model lồng nhau.
5. **Gộp phần bù vào trọng số**: phần bù ridge được cộng vào `proj`/`fc2` (cộng một bias nhỏ theo vị trí token). Model nhỏ thật cho output giống hệt model dùng mask (sai khác ~1e-7). Khi chạy ở độ phân giải khác, bias theo vị trí được nội suy bicubic như positional embedding (chứng nhận chỉ áp dụng ở độ phân giải calibration).
6. **Chứng nhận Learn-then-Test** (Hoeffding-Bentkus, fixed-sequence) trên split B, chạy trên chuỗi lồng nhau. Kết quả báo cáo trên split C.

**Vì sao chứng nhận hợp lệ.** Hoeffding-Bentkus cần loss của từng ảnh i.i.d. Cả hai quyết định được chứng nhận chỉ phụ thuộc vào **một** ảnh, khi các đối tượng cố định trước đã biết: prototype k-means (fit trên A) và gallery G (một split riêng). Vì vậy, với A và G cố định, loss trên B là i.i.d. Cam kết là: P(tỉ lệ ảnh có quyết định bị đổi ≤ α) ≥ 1 − δ, cho query cùng phân phối, so với gallery G đó. Retrieval leave-one-out bên trong B (bản trước) **không** thỏa điều kiện này nên đã bị bỏ. Thêm vào đó, script chạy một **thí nghiệm coverage**: chia ngẫu nhiên B∪C thành hai nửa `--cov_trials` lần (mặc định 200), chứng nhận trên một nửa, đo trên nửa kia; tỉ lệ vi phạm phải ≤ δ.

**Baseline ở cùng số tham số bị bỏ** (đều không nhãn, không train, cài lại trên cùng không gian đơn vị, không phải code gốc):
| tên | chọn | bù |
|---|---|---|
| `Random (mean)` / `Random (ridge)` | ngẫu nhiên | mean / ridge |
| `Global-1st (mean)` | knapsack toàn cục, chi phí bậc 1 không bù | mean |
| `Global-1st (ridge, no margin)` | knapsack toàn cục, chi phí có bù, không trọng số margin | ridge |
| `Kwon-like` | Fisher của mask (dạng không nhãn), tham lam theo importance/tham số; least-squares mask tuning (Kwon et al., NeurIPS 2022) | scale các đơn vị còn giữ |
| `FLAP-like` | fluctuation Var(a)·‖W‖², chuẩn hóa theo loại cấu trúc, toàn cục (An et al., AAAI 2024) | mean (bù bias) |
| `CORP-like` | xếp hạng cục bộ trong từng layer, sparsity đều | ridge |
| `ZipLM-like` | thứ tự cắt OBS cấu trúc trong từng layer + phân bổ toàn cục theo lỗi cục bộ (Kurtic et al., NeurIPS 2023) | ridge (= cập nhật OBS) |
| `GRACE one-shot` | GRACE không tái tuyến tính hóa | ridge |
| `GRACE w/o re-calibration` | GRACE, tái tuyến tính hóa nhưng giữ thống kê của model gốc (ablation, `--ablate_no_recal 1`) | ridge |

## Cấu trúc
```
grace/units.py    đơn vị bỏ được (head, nhóm neuron MLP) + hook
grace/prune.py    thống kê (ghi lại được ở model đã cắt), các kiểu bù, baseline CORP/FLAP/Kwon/ZipLM-like
grace/costs.py    chi phí bậc 1 với bù zero/mean/ridge, ước lượng bằng chiếu ngẫu nhiên Jacobian
grace/solve.py    độ chùng theo margin, knapsack/CVaR, phân bổ toàn cục cho ZipLM-like, random/greedy
grace/certify.py  quyết định với gallery cố định, R@1, p-value Hoeffding-Bentkus, Learn-then-Test, coverage
grace/export.py   cắt model thật + gộp phần bù (timm ViT, CLIP, SigLIP, DINOv3/Eva), bias nội suy theo độ phân giải
grace/legacy.py   hàm của vòng 1 (leave-one-out, CVaR theo margin), chỉ dùng cho poc/
grace/data.py     cache ảnh uint8 trong RAM, chuẩn hóa trên GPU
scripts/prepare_data.py   archive gốc -> ImageFolder (symlink)
scripts/run_grace.py      1 run = 1 (model, dataset)
scripts/run_queue.py      chạy mọi cặp, mỗi GPU một job song song, có resume
scripts/summarize.py      gộp mọi run -> summary.md / summary.csv / summary_tradeoff.png
notebooks/kaggle_grace.ipynb  notebook Kaggle 2×T4
poc/              thí nghiệm CPU (toy ViT trên sklearn digits) và log kết quả (vòng 1)
```

## Dataset cần chuẩn bị
Upload mỗi dataset thành **một thư mục Google Drive** (chia sẻ "anyone with the link") chứa đúng file gốc dưới đây. Sau đó dán link thư mục vào ô `DRIVE` trong notebook.

| tên | file cần có trong thư mục Drive | nguồn gốc | dung lượng | ảnh dùng (nửa sau số lớp) |
|---|---|---|---|---|
| `cub` | `CUB_200_2011.tgz` | data.caltech.edu (CUB-200-2011) | ~1.1 GB | 5,794 ảnh, lớp 101–200 |
| `cars` | `car_ims.tgz` + `cars_annos.mat` | Stanford Cars (bản dùng trong DML) | ~1.9 GB | 8,131 ảnh, lớp 99–196 |
| `pets` | `images.tar.gz` | Oxford-IIIT Pet (robots.ox.ac.uk/~vgg/data/pets) | ~0.8 GB | khoảng 3.6k ảnh, 19 lớp |
| `flowers` | `102flowers.tgz` + `imagelabels.mat` | Oxford Flowers-102 (robots.ox.ac.uk/~vgg/data/flowers/102) | ~0.35 GB | khoảng 4k ảnh, 51 lớp |
| `aircraft` | `fgvc-aircraft-2013b.tar.gz` | FGVC-Aircraft (robots.ox.ac.uk/~vgg/data/fgvc-aircraft) | ~2.6 GB | 5k ảnh, 50 lớp |

- Không có bản `car_ims.tgz + cars_annos.mat`? Bất kỳ bản Stanford Cars dạng thư mục theo lớp (có `train/` và `test/`) cũng chạy được bằng `--name cars`. Khi đó thứ tự lớp sẽ theo tên thay vì theo id chuẩn.
- Dataset khác dạng ImageFolder: dùng `--name imagefolder`.
- Nên ưu tiên CUB và Cars (hai benchmark DML chuẩn). Ba bộ còn lại dùng để chứng minh tính tổng quát.

## Model chạy
| tên ngắn | timm | tham số | ghi chú |
|---|---|---|---|
| `dinov3_s` | `vit_small_patch16_dinov3.lvd1689m` | 21M | DINOv3 ViT-S/16 (RoPE, register token) |
| `dinov3_b` | `vit_base_patch16_dinov3.lvd1689m` | 86M | DINOv3 ViT-B/16 |
| `clip_b` | `vit_base_patch16_clip_224.openai` | 86M | image tower CLIP ViT-B/16 |
| `siglip2_b` | `vit_base_patch16_siglip_224.v2_webli` | 93M | image tower SigLIP2 ViT-B/16 (MAP pooling) |

Trọng số DINOv3 có thể yêu cầu chấp nhận license trên HuggingFace. Nếu vậy, thêm HF token vào Kaggle Secret tên `HF_TOKEN`.

## Chạy trên Kaggle (2×T4)
1. Mở `notebooks/kaggle_grace.ipynb` trên Kaggle, chọn GPU **T4 ×2**, bật Internet.
2. Điền link Drive vào ô `DRIVE`.
3. **Save Version → Save & Run All (Commit)**. Notebook chạy ngầm tối đa 12 giờ. Khi chạy lại, các run đã xong sẽ được bỏ qua (resume).
4. Kết quả: `/kaggle/working/grace_runs.zip`.

**Cách notebook tận dụng 2 GPU:**
- `run_queue.py` chạy 2 job song song, mỗi GPU một job.
- Ảnh được giải mã đúng một lần vào cache uint8, sau đó mọi pass đọc từ RAM và chuẩn hóa trên GPU.
- Chạy fp16 autocast, dùng batch lớn (ViT-S 512, ViT-B 256 khi eval).

**Thời gian ước tính** (chưa đo trên T4 thật): ViT-S khoảng 15–30 phút mỗi run, ViT-B khoảng 40–70 phút mỗi run (thêm 7 baseline, tái hiệu chỉnh và đường ablation không tái hiệu chỉnh). Đủ 5 dataset × 4 model (20 run) trên 2 GPU có thể vượt 12 giờ: nên chạy theo đợt (resume tự động), hoặc đặt `EXTRA = '--step 0.1'` và/hoặc `'--ablate_no_recal 0'` cho các run phụ.

## Output của mỗi run: `outputs/<dataset>/<model>/`
| file | nội dung |
|---|---|
| `log.txt` | log dễ đọc: R@1 gốc, độ sát của mô hình chi phí, bảng so sánh ở mỗi ngân sách, LTT, coverage, tốc độ |
| `results.json` | toàn bộ số liệu |
| `curve.csv` | đường GRACE (% tham số bị bỏ → agreement / R@1 / drift) và mọi baseline |
| `fig_tradeoff.png` | biểu đồ agreement và R@1 theo % tham số bị bỏ, mọi phương pháp |
| `path_masks.npy`, `units.json` | mask lồng nhau của từng tầng; đọc kèm danh sách đơn vị |
| `W_ridge_A.npy` | chi phí có tính bù trên split A |
| `splits.npz` | chỉ số ảnh của các split A/G/B/C |

**Toàn bộ:** `outputs/summary.md` (bảng R@1, agreement, LTT + coverage, tốc độ export, độ sát của hai cách cộng chi phí), `summary.csv`, `summary_tradeoff.png`, và `_logs/` (stdout của từng job).

Các chỉ số: `r_agree` là tỉ lệ query (split C) giữ nguyên hàng xóm gần nhất trong gallery G, `p_agree` là tỉ lệ ảnh giữ nguyên prototype k-means gần nhất (lớp giả, không nhãn), `R1` là Recall@1 leave-one-out chuẩn của DML trong C (chỉ dùng nhãn để báo cáo, không được chứng nhận), `drift` là ‖f′ − f‖ trung bình.

**Độ sát của mô hình chi phí** được báo cáo cho cả hai cách cộng: tổng bình phương (dùng trong mục tiêu) và tuyến tính (cận trên theo bất đẳng thức tam giác), để chọn bằng thực nghiệm.

## Kết quả thử nghiệm CPU (thư mục `poc/`, toy ViT 3.6M tham số)

*Đây là kết quả của vòng 1, trước các sửa đổi ở trên (agreement retrieval khi đó còn là leave-one-out, chưa có tái hiệu chỉnh và các baseline mới). Chỉ dùng để minh họa; số liệu chính phải lấy từ các run trên Kaggle.*
Tỉ lệ quyết định giữ nguyên so với model gốc (phân loại prototype / retrieval):

| bỏ tham số | Random | Global-1st | CORP-like | GRACE one-shot | **GRACE** |
|---|---|---|---|---|---|
| 45% | 0.60 / 0.17 | 0.92 / 0.75 | 0.79 / 0.30 | 0.98 / 0.90 | **0.99 / 0.96** |
| 60% | 0.52 / 0.13 | 0.86 / 0.65 | 0.70 / 0.23 | 0.96 / 0.79 | **0.98 / 0.87** |
| 70% | 0.43 / 0.10 | 0.81 / 0.58 | 0.58 / 0.17 | 0.81 / 0.55 | **0.94 / 0.73** |

Toy model không dư thừa như foundation model, nên cần kết quả Kaggle để kết luận.
