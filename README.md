# GRACE: nén foundation model không train, không nhãn, có chứng nhận

**G**lobal **R**e-linearized **A**llocation with **C**ompensation and **E**mpirical certificates.

Cho một vision backbone ViT (DeiT, ViT, CLIP, SigLIP2, DINOv2/v3) và một ít ảnh **không nhãn**, GRACE cắt bỏ attention head và nhóm neuron MLP (bỏ hết các đơn vị của một site thì sublayer đó biến mất). Phương pháp không cần train lại. Kết quả là một **model nhỏ thật**, kèm chứng nhận thống kê: P(tỉ lệ quyết định bị đổi so với model gốc ≤ α) ≥ 1 − δ.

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
| `FLAP` (`flap`) | FLAP thiết lập mặc định AL-MM theo code gốc: fluctuation chuẩn hóa theo từng lớp, xóa toàn cục (run_explore.py) | mean gộp mọi token (bù bias của FLAP) |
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
scripts/summarize.py      gộp mọi run (GRACE + SOTA) -> summary.md / summary.csv / summary_tradeoff.png
grace/evalkit.py          giao thức đánh giá dùng chung (split, prototype, R@1, 20-NN, agreement)
grace/zoo.py              danh sách model dùng chung cho mọi hàng đợi
sota/run_sota.py          chạy SnapViT / VBP / ToMe bằng code gốc trên cùng giao thức
sota/run_sota_queue.py    hàng đợi SOTA, mỗi GPU một job, có resume
notebooks/kaggle_grace.ipynb  notebook Kaggle 2×T4: GRACE
notebooks/kaggle_sota.ipynb   notebook Kaggle 2×T4: SOTA bằng code gốc
notebooks/kaggle_cert.ipynb   notebook Kaggle 2×T4: nghiên cứu chứng nhận (tiêu chí thực tế, lưới 1%)
notebooks/kaggle_explore.ipynb notebook Kaggle 2×T4: khám phá phương pháp (trust region, CVaR, GRACE-MA, +RF, +EA) + leaderboard
notebooks/kaggle_round2.ipynb  notebook Kaggle 2×T4: vòng 2 (TOBS, interleaved RF, decision-aware RF, RF-self ablation)
notebooks/colab_round2.ipynb   notebook Colab 1×T4: vòng 2b theo pha (A: TOBS uniform, B: MA + TOBS(MA)), data + kết quả trên Google Drive, chạy lại là tiếp tục
notebooks/kaggle_round3.ipynb  notebook Kaggle 2×T4: vòng 3 (TOBS-global: phân bổ theo lỗi sau bù × độ nhạy embedding; ablation không độ nhạy, lambda; mức cắt 80%)
notebooks/colab_round3.ipynb   notebook Colab 1×T4: vòng 3 theo pha, data + kết quả trên Google Drive
notebooks/kaggle_round4_core.ipynb  vòng 4, track 1 (Kaggle 2×T4): thiết kế 2×2 target × bộ chọn (CORP*+RF/+RFself, TOBS-u, TOBS-self ≈ ZipLM), ZipLM-like, khớp đúng số tham số, đo tốc độ
notebooks/kaggle_round4_cv.ipynb    vòng 4, track 2 (Kaggle 2×T4): như bản Colab bên dưới
notebooks/colab_round4_cv.ipynb     vòng 4, track 2 (Colab 1×T4): đường cong lỗi sau bù đo ngoài mẫu (TOBS-gho) / nhất quán (TOBS-gc) cho phân bổ toàn cục
notebooks/kaggle_round4_method.ipynb vòng 4, ứng viên phương pháp (Kaggle 2×T4): ridge neo về trọng số pretrained, swap search, cỡ tập hiệu chỉnh, profile độ sâu
notebooks/kaggle_round5.ipynb         vòng 5 (Kaggle 2×T4): profile độ sâu giảm dần (tobs:dec), ảnh lật làm dữ liệu hiệu chỉnh (:flip), đường cong cỡ tập hiệu chỉnh (:caln<N>), ứng viên phương pháp cuối
notebooks/kaggle_round6.ipynb         vòng 6 (Kaggle 2×T4): so sánh công bằng cùng 2500 ảnh hiệu chỉnh cho mọi phương pháp (:n<N>) + FLAP (AAAI 2024, AL-MM theo code gốc)
notebooks/kaggle_round6_scale.ipynb   vòng 6 (Kaggle 2×T4): ViT-L (CLIP-L/14, DINOv2-L/14) với phương pháp cuối, CORP*+RF và FLAP, cùng 2500 ảnh
notebooks/kaggle_round4_scale.ipynb vòng 4, track 3 (Kaggle 2×T4): ViT-L (CLIP-L/14, DINOv2-L/14), cùng thiết kế 2×2
poc/              thí nghiệm CPU (toy ViT trên sklearn digits) và log kết quả (vòng 1)
```

## Bài toán và giao thức đánh giá
GRACE nén **encoder ảnh** (đầu ra là embedding). Mọi phương pháp, kể cả SOTA, được chấm theo cùng một giao thức (`grace/evalkit.py`) trên các lớp nửa sau của mỗi dataset (giao thức DML chuẩn):
- **Retrieval** (tác vụ chính): R@1 leave-one-out trong split C, và độ giữ nguyên hàng xóm gần nhất trong gallery G (`r_agree`).
- **Classification**: độ chính xác 20-NN (query C, gallery G có nhãn, giống giao thức k-NN của SnapViT/DINO), và độ giữ nguyên prototype k-means (`p_agree`).
- **Chứng nhận** (chỉ GRACE): Learn-then-Test cho hai quyết định không nhãn ở trên.

## Dataset
Mỗi dataset là **một file zip riêng** trên Google Drive (link trong `DRIVE_LINKS` của notebook). `scripts/fetch_data.py` xử lý **lần lượt từng bộ**: tải zip về, giải nén vào `/kaggle/working/GRACE/datasets`, **xóa zip ngay**, rồi gọi `scripts/prepare_data.py`. Bộ nào đã xong thì được bỏ qua khi chạy lại. Script tự tìm 5 thư mục theo tên và tạo view ImageFolder bằng symlink. Nếu không tạo được symlink thì dùng hardlink, rồi đến copy (Windows). Thay vì Drive, có thể gắn thư mục `datasets/` làm Kaggle Dataset và đặt `KAGGLE_INPUT`; gdown với file ~9 GB đôi khi bị Google giới hạn lượt tải.

| tên | thư mục | định dạng nhận được | ảnh đánh giá (nửa sau số lớp) |
|---|---|---|---|
| `cub` | `CUB_200_2011` | `images/<lớp>/` | 5.924 ảnh, lớp 101–200 |
| `cars` | `Cars196` | `anno_{train,test}.csv` + `car_data/{train,test}/<tên>/` (hoặc `car_ims` + `cars_annos.mat`) | 8.131 ảnh, lớp 99–196 (id chuẩn) |
| `aircraft` | `FGVC Aircraft` | `data/variants.txt` + `images_variant_*.txt` | 5.000 ảnh, 50 lớp |
| `pets` | `The Oxford-IIIT Pet Dataset` | `images/<Lớp>_<id>.jpg` | ~3,6k ảnh, 19 lớp |
| `flowers` | `The Oxford Flowers 102` | `{train,valid,test}/<nhãn 1..102>/` (hoặc `102flowers` + `imagelabels.mat`) | ~3,6k ảnh, 51 lớp |

## Model (`grace/zoo.py`)
Notebook chạy mặc định 5 backbone, xếp **tăng dần** theo chất lượng đặc trưng đông cứng (k-NN / retrieval trên dữ liệu fine-grained):

| # | tên ngắn | timm | tham số | huấn luyện trước |
|---|---|---|---|---|
| 1 | `deit_b` | `deit_base_patch16_224.fb_in1k` | 86M | có nhãn, ImageNet-1k |
| 2 | `vit_b` | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | 86M | có nhãn, ImageNet-21k → 1k |
| 3 | `clip_b` | `vit_base_patch16_clip_224.openai` | 86M | ảnh–text, 400M cặp |
| 4 | `siglip2_b` | `vit_base_patch16_siglip_224.v2_webli` | 93M | ảnh–text (SigLIP2), WebLI, MAP pooling |
| 5 | `dinov2_b` | `vit_base_patch14_reg4_dinov2.lvd142m` (224 px) | 86M | tự giám sát, LVD-142M, 4 register |

Thứ tự này là kỳ vọng từ các công bố; cột "full model" trong `summary.md` cho số thật trên từng dataset.

Có sẵn nhưng không chạy mặc định: `dino_b` (`vit_base_patch16_224.dino`, backbone chính của SnapViT), `dinov3_s`, `dinov3_b`, `dinov3_l` (DINOv3: cần chấp nhận license trên HuggingFace và Kaggle Secret `HF_TOKEN`).

## So sánh với SOTA bằng code gốc (`sota/`)
`sota/run_sota.py` gọi **code chính thức** của tác giả (clone ở commit cố định), dùng đúng model, split calibration A (không nhãn) và giao thức chấm điểm như GRACE, ở cùng tỉ lệ tham số bị bỏ:

| phương pháp | hội nghị | cắt gì | ghi chú |
|---|---|---|---|
| SnapViT | NeurIPS 2025 | head + neuron MLP | đối thủ trực tiếp nhất: không nhãn, không train lại; gradient DINO + tìm kiếm xNES + bù SparseGPT (`sparse-gpt-dino`) |
| VBP (Variance-Based Pruning) | ICCV 2025 (oral) | neuron MLP | `pruner.py` gốc, gộp mean vào bias, **không** fine-tune; không đạt được ngân sách vượt phần MLP |
| ToMe | ICLR 2023 | token (không bỏ tham số) | trục khác (giảm token), so ở cùng compute ước lượng; chỉ timm ViT (CLIP, SigLIP2, DINO) |

Chỉ có một sửa đổi cho tương thích: timm ≥ 1.0.20 (bắt buộc cho DINOv3) truyền thêm `is_causal` vào attention, nên các module của SnapViT được bọc để bỏ qua tham số này (luôn là False). Thuật toán của họ giữ nguyên.

Không chạy được bằng code gốc: **CORP** (chưa công bố code), **Kwon et al. 2022 / FLAP / ZipLM** (code chỉ cho BERT/LLM). Các phương pháp này được cài lại trong GRACE notebook (đánh dấu `*`). **AMP** (2026) chỉ hỗ trợ open_clip/EVA-CLIP/DINOv2 cỡ g trở lên và cần distill nên không đưa vào.

## Chạy trên Kaggle (2×T4): hai notebook
| notebook | chạy gì | output |
|---|---|---|
| `notebooks/kaggle_grace.ipynb` | GRACE + baseline/ablation trong repo | `/kaggle/working/grace_runs.zip` |
| `notebooks/kaggle_sota.ipynb` | SnapViT, VBP, ToMe bằng code gốc | `/kaggle/working/sota_runs.zip` (gộp bảng với GRACE nếu đặt `GRACE_RESULTS`) |
| `notebooks/kaggle_cert.ipynb` | Chứng nhận LTT với 6 tiêu chí (top-1, top-5, prototype, k-NN), lưới 1% tới 20%; so GRACE (có/không trust region) với CORP-like, ZipLM-like | `/kaggle/working/cert_runs_<DATASET>.zip` (`summary_cert.md`; chứng nhận lại α/δ khác offline bằng `scripts/summarize_cert.py`) |

1. Mở notebook trên Kaggle, chọn GPU **T4 ×2**, bật Internet, thêm Secret `HF_TOKEN`.
2. **Save Version → Save & Run All (Commit)**: chạy ngầm tối đa 12 giờ.
3. Job chạy theo thứ tự dataset (CUB, Cars trước), mỗi GPU một job. Quá 12 giờ thì tạo version mới, gắn output của version trước làm input và đặt `RESUME_FROM`; các run đã xong sẽ được bỏ qua.

**Thời gian ước tính** (chưa đo trên T4): GRACE với ViT-B khoảng 40–70 phút mỗi run, ViT-S 15–30 phút. SnapViT khoảng 20–40 phút mỗi run (gradient + 50 lượt xNES); VBP và ToMe vài phút. 5 dataset × 5 model cần khoảng 2–3 lần chạy 12 giờ cho GRACE và 1–2 lần cho SOTA. Muốn nhanh hơn: `EXTRA = '--step 0.1 --ablate_no_recal 0'` (GRACE), `'--snap_ga_evals 25'` (SOTA).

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

Các chỉ số: `r_agree` là tỉ lệ query (split C) giữ nguyên hàng xóm gần nhất trong gallery G, `p_agree` là tỉ lệ ảnh giữ nguyên prototype k-means gần nhất (lớp giả, không nhãn), `R1` là Recall@1 leave-one-out chuẩn của DML trong C, `knn` là độ chính xác 20-NN của C so với gallery G có nhãn (hai chỉ số này chỉ dùng nhãn để báo cáo, không được chứng nhận), `drift` là ‖f′ − f‖ trung bình.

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
