# 各模組的輸入與輸出

所有腳本的固定輸入位置由 `configs/paths.json` 決定（`src/config/gopaths.py` 讀取；可用環境變數 `GO_PATHS` 指到別的檔案）。相對路徑以 `GO_WORK` 為基準（預設 `<repo>/work`）。

## 1. 路徑設定的項目

| 鍵 | 內容 | 由誰產生 |
|---|---|---|
| `train_csv` | 主辦單位的 `train_<段位>.csv`（10 個檔案，共 1,000,000 盤） | 主辦單位（v1.0） |
| `train_csv_v11` | 同一批棋譜的 v1.1 版本（SGF 內含讓子標記 `HD`） | 主辦單位 |
| `tests` | `rank_prediction_test_public.csv`、`rank_prediction_test_private.csv`、`sample_submission_rank.csv` | 主辦單位 |
| `store` | 編碼後的訓練棋譜（每盤的著手序列與雙方棋子，`numpy.memmap`） | `prepare/prepare_v2.py` |
| `fit_set` | 擬合題的清單（見第 2 節） | 自行準備 |
| `fit_map` | 擬合題對應到 CSV 的哪幾列（見第 2 節） | 自行準備 |
| `katago_engine` | KataGo v1.18.2 執行檔（CUDA 版） | 自行下載 |
| `humansl_weights` | `b18c384nbt-humanv0.bin.gz`（給分析引擎用） | 自行下載 |
| `engine_lib_dirs` | 引擎需要的 CUDA／cuDNN 函式庫資料夾清單，會加到 `LD_LIBRARY_PATH`；系統已有時留空 | — |
| `katago_python` | KataGo v1.15.0 的 `python/` 資料夾 | 自行下載 |
| `humansl_ckpt` | `b18c384nbt-humanv0.ckpt`（給 PyTorch 微調用） | 自行下載 |
| `dense_dir` | 引擎特徵：`<組名>/`（test、fit、expand、expand2、expand3、expand4） | `engine_features/extract.py` |
| `finetune_work` | 微調的工作資料夾（`data/`、`train_rows/`、`val/`、`runs/`、`feats/`、`feats_xfit/`） | `finetune/*.py` |
| `heads_round1` | 第一輪分類頭的輸出（特徵快取、A／B／D、H3、第一輪合併） | `heads/pipeline_round1.py` |
| `heads_round2` | 第二輪分類頭的輸出（HB／HJ／HD／H3o／H3s 與之後的合併） | `heads/pipeline_round2.py`、`pipeline_round2b.py` |
| `baseline_dir` | 參考系統的輸出：`posterior.npz`、`candidate_rank.csv`（見第 2 節） | 自行準備 |
| `submissions` | 提交檔的輸出位置 | `pipeline/make_submission.py` |

## 2. 擬合題與參考後驗

除了訓練模型用的玩家之外，我們保留 880 位玩家，**完全不參與任何模型的訓練**，只用來擬合題目層級的分類頭與合併權重（以下稱「擬合題」）。相關的三個檔案要自行準備，格式如下。

**`fit_set`（npz）**

| 陣列 | 形狀 | 內容 |
|---|---|---|
| `question_id` | (Q,) 字串 | 擬合題的編號（自訂，不重複） |
| `player_id` | (Q,) 字串 | 題目所屬玩家 |
| `num_games` | (Q,) | 題目的盤數（5、10、15 或 20） |
| `y` | (Q,) | 段位類別 0–9（D、C、B、A、1D–6D） |
| `fold` | (Q,) | 折別 0／1／2；同一位玩家的題目必須在同一折 |
| `posterior` | (Q, 10) | 參考後驗（見下） |

**`fit_map`（gzip 壓縮的 JSON 陣列，順序與 `fit_set` 相同）**：每題一筆 `{"question_id", "player_id", "rank", "y", "size", "color", "role": "fit", "oof_index", "sources": [{"file_idx", "row_idx"}, …]}`。`file_idx` 是段位檔案的序號（0 = D … 9 = 6D），`row_idx` 是該 CSV 的列號（表頭為第 1 列，第一筆資料為 2）。

我們實際使用的擬合題（清單屬於競賽資料的衍生檔，不放在 repo）：

* 880 位玩家、4,567 題、22,835 盤不重複的棋；各段位人數為 D 102、C 106、B 113、A 163、1D 52、2D 66、3D 72、4D 68、5D 72、6D 66。
* 每題的棋都是同一種執色、同一位玩家；5／10／15／20 盤的題數為 1,574／1,274／976／743，每位玩家 1 至 8 題（視棋譜數量而定）。同一位玩家的兩題若有共同的棋，一定是包含關係（例如 5 盤題是 10 盤題的子集）；只含讓子標記 `HD` 為 0 或 1 的對局。
* 折別以 `src/prepare/frozen_group_split.py` 的 `fold_ids(y, player_id, n_splits=3, seed=20261106)` 指定（等同 scikit-learn 1.5.1 的 `StratifiedGroupKFold`），三折各有 1,510／1,517／1,540 題、294／292／294 位玩家。

**參考後驗**：`fit_set` 的 `posterior` 與 `baseline_dir/posterior.npz`（陣列 `question_ids`、`probabilities`，800 × 10）是一個「參考系統」對擬合題（out-of-fold）與測試題的後驗機率；`baseline_dir/candidate_rank.csv` 是它的提交檔。程式只在兩個地方用到它：各分類頭報告中「相對於參考系統的增益」，以及合併時名為 `baseline` 的候選成員。我們使用的是第一週的基準系統（Public 0.6677；程式不在本 repo 內）。它在最終合併中的權重為 0，從合併中拿掉後 800 題的預測完全相同（見 [VERIFICATION.md](VERIFICATION.md)），所以沒有這個系統時，可以用任何合法的機率矩陣代替（例如每列都填擬合題的類別比例），並在最後一步加上 `--drop baseline`。

微調資料的前處理（`finetune/dataprep.py`）會檢查擬合玩家與驗證玩家名單的雜湊值以及訓練盤數，這些常數寫在檔案開頭（`FIT_SHA`、`VAL_SHA` 與盤數檢查），對應的是我們的名單；換成別的擬合玩家時要一併更新。

## 3. 棋譜 store（`store/`）

`prepare/stage0.py audit` 先檢查 10 個 CSV（欄位、SGF 語法、重複棋譜）並寫出 `dataset-manifest.json`；`prepare/prepare_v2.py` 依這份清單把每盤棋重播一次，存成每個段位檔案一個資料夾的 `numpy.memmap`：著手序列、每一手的執色、每顆棋子的落點與存活區間，以及每盤的玩家、段位、目標玩家執色與原始列號。微調與特徵抽取都從這裡讀棋步；讓子標記 `HD` 另外從 v1.1 的 CSV 讀取，並逐列核對兩個版本的棋譜相同。

## 4. 引擎特徵（`dense_dir/<組名>/`）

`engine_features/extract.py` 以 KataGo 分析引擎（`maxVisits = 1`，只取網路輸出）對每一盤棋的**每一手、雙方**各做 17 次查詢，每次指定一個 HumanSL 段位條件（`rank_18k` … `rank_9d`）。

| 檔案 | 內容 |
|---|---|
| `plan.json`、`index/games.json`、`index/players.json`、`index/questions.json` | 這一組要處理的棋譜、所屬玩家與題目（`plan.py` 產生） |
| `packed/s<編號>.npz` | 每 256 盤一個檔：`game_key`、`player_id`、`label`、`hd`、`komi`、`target_color`、`status`、`offsets`，以及逐手的 `turn`、`mover`、`gtp`、`is_target`、`logp`（手數 × 17，實際著手在各段位條件下的 log 機率）、`entropy`、`top1`、`played_rank`、`wr`、`lead`（各條件下的勝率與目數）、`winrate`、`score_lead`（`rank_9d` 條件）、`root9d` |
| `done/`、`claims/` | 已完成與處理中的分片；多個工作可同時處理同一組，中斷後重新提交會接續 |
| `manifest.json`、`SHA256SUMS` | 全部分片完成後由 `post.py` 寫出；後續步驟以 `manifest.json` 是否存在判斷該組是否完成 |
| `consistency.json`（僅 fit、test） | 與參考系統快取特徵的比對紀錄；沒有那些快取時只會記下錯誤訊息，不影響流程 |

各組的定義（`plan.py`）：`test` 為 800 題、10,000 盤；`fit` 為擬合題的 22,835 盤；`expand` 為其餘每位訓練玩家以固定種子排列後的前 20 盤（只取 `HD` 為 0 或 1 的棋），`expand2`、`expand3`、`expand4` 依序為第 21–40、41–60、61–80 盤。貼目依 `HD` 設為 6.5（0）或 0.5（1）。

## 5. 微調 HumanSL（`finetune_work/`）

| 檔案 | 內容 | 產生者 |
|---|---|---|
| `data/games.npz`、`players.json`、`val_questions.json`、`dataprep_summary.json` | 每盤的角色（訓練／驗證／擬合）、`HD`、驗證題 | `dataprep.py` |
| `val/val_rows.npz` | 驗證題中目標玩家每一手的網路輸入 | `gen_val.py` |
| `train_rows/shard_*.npz` | 訓練列：位元壓縮的 22 個盤面平面、19 個全域特徵、實際著手、類別、是否為目標玩家 | `gen_train.py` |
| `data/mapping.json` | 10 個類別對應的 HumanSL 段位條件（訓練前由資料決定） | `map_profiles.py` |
| `runs/<設定>/` | `config.json`、`eval_step*.json`（每 0.5 epoch 的驗證分數）、`model_step*.pt`、`last.pt` | `train_ft.py` |
| `runs/selection.json` | 第一輪三個設定中驗證分數最高的權重 | `select_best.py` |
| `feats/{fit,test}/<game>.npz`、`member_{fit,test}.npz` | 第一個微調模型的逐手 10 類 log 機率，以及每題 84 維的摘要特徵 | `infer_feats.py`、`make_members.py` |
| `data/xfit_split.json`、`data/xfit_allowed.npz` | 訓練玩家對半分成 K1／K2，以及兩個交叉擬合模型各自可用的訓練列 | `xfit_prep.py` |
| `feats_xfit_stage/<組>/<M1 或 M2>/`、`feats_xfit/<組>/` | 兩個交叉擬合模型的逐手 log 機率，以及合併後的版本（`manifest.json` 表示該組完成） | `infer_xfit.py`、`merge_xfit.py` |

`feats_xfit` 中每盤棋的 `logp` 形狀為（手數, 10）：擴充玩家的棋由**沒看過該玩家**的那個模型計算；擬合題與測試題的棋同時保留兩個模型的結果（`logp_m1`、`logp_m2`）。

## 6. 題目層級的分類頭（`heads_round1/`、`heads_round2/`）

| 資料夾 | 內容 |
|---|---|
| `cache/`、`cache_g1/`、`cache_g3/`、`cache_g3m/` | 每盤棋可加總的統計量（`*_cache.npz`）與題目／玩家清單（`*_catalog.json`）；`cache_g3m` 另含逐手輸入 |
| `abc_*/abc_posteriors.npz`、`d_*/d_<折>.npz` | 分類頭 A、B（`run_abc.py`）與 D（`run_d.py`）的 out-of-fold 與測試後驗 |
| `g3_members/h3_{fit,test}.npz` | 分類頭 H3 的後驗 |
| `final_g1g2/`、`final_g3/` | 第一輪的合併（`run_final.py`）：`final_posteriors.npz` 內有每個成員與合併的 `oof_<名稱>`、`test_<名稱>`，以及 `question_id`、`test_question_id` |
| `cache_hx/` | 微調特徵的題目統計（`hx_cache.npz`）與逐手輸入（`hs_moves.npz`） |
| `hb/`、`hj/`、`hd/`、`h3o/`、`h3s/` | 第二輪各分類頭的後驗與報告 |
| `final/`、`final_e5/`、`final_e6/` | 第二輪的合併；最終系統讀取 `final/final_posteriors.npz`（HB、HJ、HD）與 `final_e5/e5_posteriors.npz`（H3o、H3s） |

每個分類頭都輸出兩種後驗：擬合題的 out-of-fold 後驗（3 折，同一位玩家不跨折）與以全部擬合題訓練後對測試題的後驗。名稱以 `_uni` 結尾的版本另外除以訓練資料的類別比例（等同假設各類別機率相同）。

## 7. 最終輸出（`submissions/final/`）

| 檔案 | 內容 |
|---|---|
| `submission.csv` | `question_id,pred_rank`，800 列，順序與 `sample_submission_rank.csv` 相同，CRLF 換行 |
| `pool_posteriors.npz` | 合併後的後驗：`oof`（4,567 × 10）、`test`（800 × 10） |
| `report.json` | 合併權重（三折與全部擬合題）、各成員與合併的 out-of-fold 分數（整體、依盤數、依類別、混淆矩陣）、提交檔的格式檢查與 sha256 |
