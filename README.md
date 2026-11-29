# AI CUP 2026 圍棋棋力與風格預測競賽 — 競賽二：從圍棋棋譜預測玩家棋力等級

隊伍：TEAM_11542

Private leaderboard：0.7373199 / Rank 24（Public leaderboard：0.7685244 / Rank 20，共 175 隊）

本專案是 AI CUP 2026 秋季賽「競賽二：從圍棋棋譜預測玩家棋力等級」的完整解法。每一題給定同一位玩家的 5、10、15 或 20 盤棋，要判斷這位玩家屬於 10 個段位類別（D、C、B、A、1D–6D）中的哪一類；答對得 1 分，差一級得 e⁻¹ 分。我們用圍棋 AI「KataGo HumanSL」逐手評估雙方的每一步棋——原始網路在 17 個段位條件下的著手機率，加上以競賽資料微調成 10 個類別的版本——再用多個題目層級的分類頭彙整成段位的後驗機率，以非負權重合併後，依競賽指標做貝氏決策。

![系統架構](images/architecture.png)

上圖（a）為訓練流程，（b）為判讀（推論）流程。

---

## 方法摘要 (Method)

| 階段       | 作法                                                                                                                                                                                    | 對應程式                                                 |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| 1 引擎特徵 | 原始 HumanSL 網路（不改權重）經 KataGo 分析引擎，對每盤棋**雙方的每一手**在 17 個段位條件（18k–9d）下各查詢一次：實際著手的 log 機率、policy 的熵與最大機率、該手的機率名次、勝率與目數 | `src/engine_features/`                                   |
| 2 微調特徵 | 把 HumanSL 的段位輸入換成競賽的 10 個類別後微調 policy；訓練玩家對半分成兩份各訓練一個模型，每盤棋都由「沒看過該玩家」的模型計分（交叉擬合），得到每一手的 10 類 log 機率               | `src/finetune/`                                          |
| 3 分類頭   | 把一題的所有棋彙整成特徵或直接輸入集合模型，輸出 10 類後驗：邏輯斯迴歸（A、H3、H3o、H3s）、LightGBM（B、HB、HJ）、盤內 Transformer 加跨盤 DeepSets 的集合模型（D、HD）                  | `src/heads/`                                             |
| 4 合併     | 14 個成員的 log 後驗以非負權重加總並加上類別偏移（log-linear pooling），權重在 880 位保留玩家的 4,567 題上擬合                                                                          | `src/heads/run_e6.py`、`src/pipeline/make_submission.py` |
| 5 決策     | 依競賽指標做貝氏決策：選期望得分最高的類別，而不是機率最大的類別                                                                                                                        | `src/pipeline/make_submission.py`                        |

名詞：**擬合題**是 880 位保留玩家（不參與任何模型的訓練）的 4,567 道仿真題，用來訓練分類頭、擬合合併權重並估計分數；**擴充玩家**是其餘 7,089 位訓練玩家，每人取 20–80 盤，隨機組成 5／10／15／20 盤的題目來訓練分類頭。

### 成績 (Results)

|                                         | 分數                               | 名次     |
| --------------------------------------- | ---------------------------------- | -------- |
| Public leaderboard（400 題）            | 0.7685244                          | 20 / 175 |
| Private leaderboard（另外 400 題）      | 0.7373199                          | 24 / 175 |
| 擬合題上的 out-of-fold 分數（4,567 題） | 0.7637（95% 信賴區間 0.747–0.780） | —        |

Private 比 Public 低 0.031。兩個排行榜各以 400 題計分；依系統自己的後驗，兩組題目的期望得分分別是 0.7695 與 0.7605，400 題分數的標準差約 0.015（800 題約 0.011）。Public 與預期幾乎相同，Private 比預期低 1.5 個標準差；800 題合計為 0.7529，比預期的 0.7650 低 1.1 個標準差。這個差距還在抽樣誤差的範圍內，不過 Public 分數參與過兩項決定（保留訓練資料的類別先驗、撤回兩個修正），可能略為偏高；以 800 題合計的 0.753 描述本系統在測試題上的水準較為持平。

每一次上傳的 Public 分數（依上傳順序）；空心圓是最後採計的檔案在 Private 的分數：

![Public 分數進展](images/public_progress.png)

各分類頭單獨的分數與它在最終合併中的權重（擬合題上的 out-of-fold 分數）：

![分類頭與合併權重](images/members.png)

微調讓 HumanSL 從「預測人類下哪裡」變成可以直接比較段位的模型：

![微調](images/finetune_curve.png)

成功與失敗的實驗：

![實驗結果](images/experiments_forest.png)

錯誤分析：誤判幾乎都落在相鄰類別，1D–3D 最難分；分數主要受每題盤數限制。

![混淆矩陣](images/confusion.png)

![盤數與分數](images/games_curve.png)

![成功與失敗的例子](images/examples.png)

---

## 專案結構

```
2026_AICUP_Go_Rank_Prediction/
├── README.md
├── requirements.txt
├── configs/
│   ├── paths.example.json        # 資料與中間產物的位置（複製成 paths.json 後修改）
│   └── final_system.json         # 最終合併的成員、設定與競賽期間記錄的權重／雜湊值
├── docs/
│   ├── PIPELINE.md               # 各模組的輸入／輸出與中間檔格式
│   ├── EXTERNAL_RESOURCES.md     # 預訓練模型、開源程式與授權
│   └── VERIFICATION.md           # 重現性檢查的範圍與結果
├── images/                       # 架構圖與實驗結果圖（make_figures.py 可重新產生）
├── slurm/                        # Slurm 範例腳本
└── src/
    ├── config/gopaths.py         # 路徑設定
    ├── prepare/                  # 資料稽核、棋譜 store、擬合題的分折
    ├── engine_features/          # 階段 1：KataGo 分析引擎的逐手特徵
    ├── finetune/                 # 階段 2：微調 HumanSL、交叉擬合、逐手 10 類 log 機率
    ├── heads/                    # 階段 3–4：特徵、分類頭、合併、合成資料測試
    └── pipeline/make_submission.py   # 階段 4–5：由成員後驗算到提交檔
```

---

## 環境配置 (Installation)

實際使用的環境：Red Hat Enterprise Linux 9.6、NVIDIA H200（單張 143 GB）、Slurm。分類頭與合併使用 Python 3.11.17、PyTorch 2.6.0（CUDA 12.4 版）；引擎特徵與微調當時在另一個環境執行（Python 3.9.21、PyTorch 2.5.1）。

### 1. 建立 Python 環境

```bash
conda create -n go-rank python=3.11 -y
conda activate go-rank
```

### 2. 安裝套件

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 3. 取得 KataGo 與 HumanSL 權重

```bash
export GO_WORK=/path/to/work          # 所有資料與中間產物的根目錄（預設為 <repo>/work，已列入 .gitignore）
mkdir -p $GO_WORK/third_party && cd $GO_WORK/third_party
# 分析引擎（CUDA 版）與引擎用的權重
wget https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda12.5-cudnn9.8.0-linux-x64.zip
unzip katago-v1.18.2-cuda12.5-cudnn9.8.0-linux-x64.zip -d katago
wget https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz
# PyTorch 微調用的原始碼與權重
git clone --branch v1.15.0 --depth 1 https://github.com/lightvector/KataGo.git KataGo-v1.15.0
wget https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.ckpt
```

引擎需要 CUDA 12 與 cuDNN 9.8 的函式庫；系統沒有時，把函式庫所在的資料夾列在 `configs/paths.json` 的 `engine_lib_dirs`。發布的 `katago` 是 AppImage，我們的叢集不能直接執行，所以先用 `./katago --appimage-extract` 解開，再把 `katago_engine` 指到解開後的 `squashfs-root/AppRun`。微調只使用 KataGo 的 `python/` 資料夾。

### 4. 放置資料並設定路徑

```bash
cp configs/paths.example.json configs/paths.json   # 依實際位置修改；相對路徑以 $GO_WORK 為基準
```

- `data/training/`：主辦單位的 `train_*.csv`（10 個檔案）；`data/training-v1.1/`：含讓子標記 `HD` 的 v1.1 版本
- `data/tests/`：兩個測試 CSV 與 `sample_submission_rank.csv`
- `fit/`：擬合題的清單（自行準備，格式見 [docs/PIPELINE.md](docs/PIPELINE.md) 第 2 節）
- 各項目的說明見 [docs/PIPELINE.md](docs/PIPELINE.md)

---

## 功能使用說明 (Usage)

以下每一步都在計算節點上執行（`slurm/` 內有範例腳本）。多數腳本會檢查環境變數 `SLURM_JOB_ID`，在登入節點上會直接結束（我們的叢集規定不可在登入節點運算，所有步驟也都只在 Slurm 工作中執行過）。

### 1. 資料稽核與棋譜前處理

```bash
python src/prepare/stage0.py audit --csv $GO_WORK/data/training/train_{D,C,B,A,1D,2D,3D,4D,5D,6D}.csv \
    --db $GO_WORK/stage0/audit.sqlite --manifest $GO_WORK/stage0/dataset-manifest.json
python src/prepare/prepare_v2.py --csv $GO_WORK/data/training/train_{D,C,B,A,1D,2D,3D,4D,5D,6D}.csv \
    --audit-manifest $GO_WORK/stage0/dataset-manifest.json --out $GO_WORK/store --workers 12 --chunk 200
```

- **功能**：檢查 100 萬盤棋譜（欄位、SGF 語法、重複），再把每盤棋重播一次，存成可隨機讀取的著手序列。
- **輸出**：`stage0/dataset-manifest.json`、`store/`。

### 2. 準備擬合題

保留一批不參與訓練的玩家，替每人組出 5／10／15／20 盤的題目，寫成 `fit/fit_set.npz` 與 `fit/fit_map.json.gz`（格式與我們實際使用的組成見 [docs/PIPELINE.md](docs/PIPELINE.md) 第 2 節）。折別用下面的函式指定，同一位玩家的題目都在同一折：

```python
import sys; sys.path.insert(0, "src/prepare")
from frozen_group_split import fold_ids
fold = fold_ids(y, player_id, n_splits=3, seed=20261106)   # y：類別 0–9；player_id：每題所屬玩家
```

### 3. 引擎特徵

```bash
python src/engine_features/extract.py --groups test,fit,expand,expand2 \
    --engines-per-gpu 4 --parsers 1 --threads 96 --batch 64 --servers 1 --max-inflight 16000 \
    --extra nodeTableShardsPowerOfTwo=8,subtreeValueBiasTableNumShards=256
python src/engine_features/extract.py --groups expand3,expand4 \
    --engines-per-gpu 4 --parsers 1 --threads 96 --batch 64 --servers 1 --max-inflight 16000 \
    --extra nodeTableShardsPowerOfTwo=8,subtreeValueBiasTableNumShards=256
```

- **功能**：先規劃每一組要處理的棋（`test`：800 題 10,000 盤；`fit`：擬合題的 22,835 盤；`expand`–`expand4`：每位擴充玩家固定順序的第 1–20、21–40、41–60、61–80 盤），再以每張 GPU 4 個引擎逐手查詢 17 個段位條件。可以同時提交多個工作，中斷後重新提交會接續。
- **輸出**：`engine_features/<組>/packed/*.npz`、`manifest.json`。六組共 377,043 盤、8,400 萬手、14.3 億次查詢；我們共用了約 57 個 GPU 小時。

### 4. 微調 HumanSL（第一個模型）

```bash
python src/finetune/dataprep.py                                              # 玩家分組、150 位驗證玩家、每盤的 HD
python src/finetune/gen_val.py                                               # 驗證題的網路輸入
python src/finetune/gen_train.py --shard 0 --num-shards 2 --workers 47 --runs 4   # 訓練列（--shard 1 再執行一次）
python src/finetune/map_profiles.py --which model                            # 10 個類別對應的段位條件
sbatch slurm/finetune_round1.sbatch
```

- **功能**：`finetune_round1.sbatch` 在 8 張 GPU 上依序做：試跑 → F1、F2 兩個設定並行 → F3 → 以驗證分數挑選權重（`select_best.py`）→ 計算測試題與擬合題的逐手 10 類 log 機率（`infer_feats.py`）→ 檢查（`check_feats.py`）→ 每題 84 維的摘要特徵（`make_members.py`）。單一設定也可以直接執行：`torchrun --standalone --nproc_per_node=4 src/finetune/train_ft.py --config src/finetune/configs/F2.json --out $GO_WORK/finetune/runs/F2`。
- **輸出**：`finetune/runs/<設定>/model_step*.pt`、`finetune/feats/`、`finetune/member_{fit,test}.npz`。約 23 個 GPU 小時。

### 5. 交叉擬合的兩個微調模型

```bash
python src/finetune/xfit_prep.py                                    # 訓練玩家對半分成 K1／K2
sbatch --export=ALL,HALF=1 slurm/finetune_crossfit.sbatch
sbatch --export=ALL,HALF=2 slurm/finetune_crossfit.sbatch
```

- **功能**：各以一半的玩家訓練模型 M1、M2（設定同 F2），再對六組棋計算逐手 log 機率並合併：擴充玩家的棋只取「沒看過該玩家」的模型，擬合題與測試題同時保留兩個模型的結果。
- **輸出**：`finetune/feats_xfit/<組>/`。約 70 個 GPU 小時。

### 6. 第一輪分類頭（引擎特徵）

```bash
cd src/heads
python pipeline_round1.py caches     # 合成資料測試 + 擬合題／測試題的特徵快取
python pipeline_round1.py g1g2       # A、B、D（擴充資料兩份）與第一次合併
python pipeline_round1.py g3         # A3、B3、D3（擴充資料四份）、H3 與合併
```

- **功能**：把每盤棋壓成可加總的統計量，再訓練題目層級的分類頭；每個分類頭都輸出擬合題的 out-of-fold 後驗（3 折）與測試題的後驗。加上 `--dry-run` 只列出會執行的指令。
- **輸出**：`heads_round1/final_g1g2/`、`final_g3/`、`g3_members/`。單張 GPU 共約 3 小時多。

### 7. 第二輪分類頭（微調特徵）

```bash
python pipeline_round2.py main       # 測試 → 洩漏檢查 → 微調特徵快取 → HB ‖ HJ ‖ HD → 合併
python pipeline_round2b.py           # H3o、H3s 與合併
```

- **輸出**：`heads_round2/final/final_posteriors.npz`（HB、HJ、HD）、`final_e5/e5_posteriors.npz`（H3o、H3s）。單張 GPU 約 1.5 小時，其中集合模型 HD 約 73 分鐘。

### 8. 最終合併並產生提交檔

```bash
cd ../..
python src/pipeline/make_submission.py --config configs/final_system.json
```

- **功能**：讀取 14 個成員的後驗 → 在三折內與全部擬合題上擬合非負的合併權重 → 對測試題做貝氏決策 → 寫出 `submission.csv` 並檢查格式；`--check-against <csv>` 可與另一份提交檔逐位元比對，`--drop <成員>` 可把某個成員排除在外。
- **輸出**：`submissions/final/submission.csv`、`report.json`（權重、擬合題上各成員與合併的分數、混淆矩陣）、`pool_posteriors.npz`。約 40 秒。

---

## 重現性說明 (Reproducibility)

整理成本 repo 之後，我們在同一座叢集上做了下列檢查（細節與限制見 [docs/VERIFICATION.md](docs/VERIFICATION.md)）：

| 檢查                                                                    | 結果                                                                                                                                       |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `make_submission.py` 由快取的 14 個成員後驗重新擬合合併權重並產生提交檔 | 與實際上傳的檔案**逐位元相同**（sha256 `1d2ba588…fbfb3`，800 列差異為 0）；合併權重、合併後的後驗與競賽期間的紀錄完全相同                  |
| 拿掉權重為 0 的成員（包含不在本 repo 的參考系統 `baseline`）            | 提交檔仍逐位元相同：最終預測只取決於 A3、HB、HJ、HD、H3o、H3s                                                                              |
| 以 repo 內的程式從特徵快取重新訓練分類頭                                | A3、HB、HJ、H3o、H3s 的後驗與存檔完全相同；HD（GPU 上訓練的集合模型）在統計上相同，用它重做最終合併後，800 題中有 797 題的預測與上傳檔相同 |
| 合成資料測試（`python src/heads/selftest.py`）                          | 39 項全部通過                                                                                                                              |
| 微調程式：輸入特徵與 KataGo 參考實作比對、訓練腳本試跑                  | 通過                                                                                                                                       |
| 全部模組匯入                                                            | 通過                                                                                                                                       |

引擎特徵抽取與 HumanSL 微調沒有在整理後重跑（共約 150 個 GPU 小時）；這些腳本是當時使用的程式，只做了路徑替換。重新訓練的權重不會逐位元相同，分數應在種子變異範圍內。

---

## 參數設定摘要 (Parameters)

- **引擎特徵**：KataGo v1.18.2、`maxVisits = 1`、`nnRandomize = false`；日本規則，貼目依讓子標記設為 6.5（`HD` 0）或 0.5（`HD` 1）；17 個段位條件 `rank_18k`–`rank_9d`。
- **微調**：只更新主幹、metadata 編碼器與 policy 頭；10 個類別對應到 `rank_7k`–`rank_3d` 的 metadata；目標玩家的著手權重 1、對手著手 0.5（對手著手只取 `HD` 為 0 的對局）；AdamW、學習率 1e-4、2% warm-up 後 cosine 衰減到 10%、總批次 1,024、2 個 epoch、8 向對稱擴增、bfloat16、梯度裁剪 1.0。
- **題目特徵**：引擎特徵 467 維（各段位條件的平均 log 機率與置中值、分布摘要、名次、目數損失的分布、依勝負分組的對手統計等，分全局／開局／中盤／終盤）；微調特徵 84 維（本人與對手的著手，在全局與開局／中盤／終盤三段的類別置中平均 log 機率，加上手數）或 208 維（再加離散度、相鄰類別票數等）。
- **A／H3 類（邏輯斯迴歸）**：標準化後的多項式邏輯斯迴歸，L2 係數由內層驗證在 1e-4–1e-2 中選擇，再對四種盤數各擬合一個溫度。
- **B／HB／HJ（LightGBM）**：學習率 0.03、15 片葉、每葉至少 50 筆、特徵抽樣 0.3、樣本抽樣 0.8、L2 1.0；以 15% 擬合玩家提前停止後用全部資料重訓。
- **D／HD（集合模型）**：每手 98（或 98 + 12）維 → 兩層 MLP（128 維）→ 2 層 pre-LN Transformer（4 頭、前饋 256、dropout 0.1）→ 盤內對本人著手、對手著手取平均並取最大值 → 跨盤取平均與最大值 → MLP 輸出 10 類；40 個 epoch、每批 32 題、AdamW 3e-4、weight decay 0.01、標籤平滑 0.1（分給相鄰類別）；以訓練折中 10% 的擬合玩家挑選 epoch 並校正溫度，5 個種子平均。
- **分類頭的訓練資料**：擬合題的訓練折，加上擴充玩家隨機組成的題目（盤數比例同擬合題），並依類別比例加權；邏輯斯迴歸與 LightGBM 為每位擴充玩家固定抽 8 題，集合模型每一步重新抽題。
- **合併**：p(c) ∝ exp(Σ wₘ log pₘ(c) + b_c)，wₘ ≥ 0，L2 係數 1e-3，L-BFGS-B。
- **決策**：選 j 使 Σᵢ pᵢ·U[i, j] 最大，U 在對角線為 1、相鄰類別為 e⁻¹。

---

## 外部資源 (External resources)

| 資源                                | 用途                                             | 來源與授權                                            |
| ----------------------------------- | ------------------------------------------------ | ----------------------------------------------------- |
| KataGo HumanSL `b18c384nbt-humanv0` | 原始權重產生引擎特徵；微調後產生 10 類逐手機率   | KataGo v1.15.0 release；KataGo Neural Network License |
| KataGo 分析引擎 v1.18.2             | 執行 HumanSL 網路（不做搜尋）                    | https://github.com/lightvector/KataGo （MIT 式授權）  |
| KataGo 原始碼 v1.15.0（`python/`）  | 盤面規則、網路輸入特徵、PyTorch 模型定義         | 同上                                                  |
| 開源套件                            | PyTorch、NumPy、SciPy、LightGBM、sgfmill、pytest | 各套件的開源授權                                      |
