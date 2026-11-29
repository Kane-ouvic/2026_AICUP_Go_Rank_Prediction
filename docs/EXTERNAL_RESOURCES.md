# 外部資源

競賽規則允許使用公開的外部資料、開源程式與預訓練模型，但必須在報告中註明。本文件列出最終系統實際用到的外部資源。**本解法沒有使用競賽以外的任何棋譜資料。**

## 1. 預訓練模型

| 項目 | 內容 |
|---|---|
| 模型 | KataGo HumanSL `b18c384nbt-humanv0`（18 個 nested-bottleneck 區塊、384 通道；以人類對局訓練、可指定段位條件的 policy／value 網路） |
| 引擎用權重 | https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz （99,066,230 bytes，sha256 `637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5`） |
| PyTorch 權重 | https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.ckpt （323,752,318 bytes，sha256 `84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27`）；使用其中的 `model` 權重 |
| 授權 | KataGo Neural Network License（https://katagotraining.org/network_license/ ） |
| 用途 1 | 權重不變，透過分析引擎取得每一手在 17 個段位條件下的 log 機率、勝率與目數（`src/engine_features/`） |
| 用途 2 | 以競賽訓練棋譜的 10 個段位類別微調（`src/finetune/train_ft.py`），輸出每一手的 10 類 log 機率 |

sha256 是我們下載後自行計算的（發布頁沒有附雜湊值）。

## 2. 開源程式

| 項目 | 版本與來源 | 用途 | 授權 |
|---|---|---|---|
| KataGo 分析引擎 | v1.18.2，`katago-v1.18.2-cuda12.5-cudnn9.8.0-linux-x64.zip`（https://github.com/lightvector/KataGo/releases/tag/v1.18.2 ，sha256 `8c39d9ac1053f0e0eff0b0d376fcc2b7503e8caf44020710dda758de53a802f8`） | 執行 HumanSL 網路（`maxVisits = 1`，不做搜尋） | MIT 式授權（另含第三方元件聲明） |
| KataGo 原始碼的 `python/` 資料夾 | v1.15.0（https://github.com/lightvector/KataGo ） | 盤面規則、網路輸入特徵、PyTorch 模型定義、段位條件的 metadata 編碼（`board.py`、`features.py`、`model_pytorch.py`、`modelconfigs.py`、`sgfmetadata.py`） | 同上 |
| cuDNN 9.8 | `nvidia-cudnn-cu12` 9.8.0.87（PyPI） | 引擎的執行期函式庫 | NVIDIA 授權 |
| scikit-learn 1.5.1 的 `StratifiedGroupKFold` | 以 NumPy 重寫其指派演算法（`src/prepare/frozen_group_split.py`） | 擬合題的 3 折切分 | BSD-3-Clause |
| PyTorch、NumPy、SciPy、LightGBM、sgfmill、pytest | 見 `requirements.txt` | 訓練、最佳化、SGF 解析、測試 | 各套件的開源授權 |

我們沒有修改 KataGo 的原始碼；`src/finetune/kgfeat.py` 是以 NumPy 重新實作的向量化輸入特徵（與 KataGo 的 Python 參考實作逐位元比對，`test_kgfeat.py`），`src/finetune/hsl_model.py` 載入官方權重後只執行 policy 頭。

## 3. 競賽資料

| 項目 | 來源 |
|---|---|
| 訓練棋譜 v1.0／v1.1 | https://github.com/AILAB-NDHU/aicup2026-go-dataset （v1.1 在 SGF 中加入讓子標記 `HD`） |
| 測試題與提交範例 | AIdea 競賽平台 |

資料集只用於本競賽；本專案把玩家一律當作匿名代號處理，不嘗試辨識任何真實使用者，repo 內也不包含任何棋譜、玩家名單或預測結果。

## 4. 參考的方法

* 以「多個棋力等級的 policy」估計棋力的想法來自 Kuboki 等人（2025）與 Chen 等人（2025）；我們沒有使用他們的程式或模型。
* 類別先驗偏移的 EM 估計（Saerens 等人，2002）只用來分析測試集的類別組成，沒有用在最終預測。
* 未採用的實驗（程式不在本 repo）另外試過 KataGo 的標準對弈網路（kata1-b18c384nbt、kata1-b28c512nbt）加搜尋的著手品質特徵，以及本隊競賽一解法中以公開棋譜訓練的棋風編碼器；兩者都沒有進入最終系統或任何上傳檔，細節見競賽報告第陸、捌節。

## 5. 生成式 AI 工具

本專案的程式撰寫、實驗排程與文件整理使用了 AI 程式助理（Anthropic Claude Code，早期另使用 Cursor 與 OpenAI Codex）。每一項方法的取捨都以事先寫定的規則在擬合題上驗證；提交的預測結果完全由程式產生，沒有任何人工修正。
