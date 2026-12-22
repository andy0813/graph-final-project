# 初始 AIG 圖結構對邏輯合成品質（Area / Delay）的預測研究（OpenABC-D）

> 圖形理論期末專題 · 組別：第 1 組 · 成員：龔品宇（簡報與講稿文案）、張宇辰（程式碼、實驗分析、展示網頁）

## 研究問題

- **RQ1**：初始電路圖結構是否能預測合成品質（Area、Delay）？
- **RQ2（主要問題）**：在合成操作序列之外加入電路圖結構特徵，能否改善合成品質預測？
- **RQ3**：不同圖論特徵對 Area 與 Delay 的預測影響是否不同？

## 研究假設

| 假設 | 內容 | 驗證方式 |
|---|---|---|
| H1 | 初始 AIG 的圖結構特徵具有預測合成品質的能力 | 訓練 Graph-only 模型（Model B） |
| H2 | 結合圖結構特徵與合成操作序列，能改善預測效果 | E1：A vs C；E2：B vs C |
| H3 | 不同圖論特徵對 Area 與 Delay 的預測貢獻不同 | E3、E4 消融實驗，以及特徵重要性分析 |

## 圖論特徵（12 個）

程式位置：[graphrec/graph_features.py](graphrec/graph_features.py)。AIG 是有向無環圖（DAG）。官方資料的邊方向是「接收端 → 訊號來源」，計算路徑時改用訊號方向，以 Kahn 拓撲排序逐層求最長路徑。

| 類別 | 特徵 | 圖論概念 |
|---|---|---|
| 規模 | Node Count、Edge Count、Internal (AND) Count（皆取 log）、Internal Ratio | 頂點、邊 |
| 路徑 | Longest Path、Depth P50、Depth P95（內部節點層級分布，皆取 log） | 最長路徑、深度分布 |
| 扇出 | Fan-out Mean、Std、Max（皆取 log）、Fan-out Gini | 出度分布 |
| 反相 | NINV Ratio：AND 閘輸入中反相邊的比例 | 邊屬性 |

## 三組模型

所有模型都用同一種學習器：Ridge 線性迴歸。正則化強度用分組交叉驗證（GroupKFold）選擇，預測目標是 log(Area) 與 log(Delay)。

| 模型 | 輸入 | 維度 |
|---|---|---|
| Model A：Recipe-only | 20 次合成操作的 one-hot | 140 |
| Model B：Graph-only | 12 個圖特徵 | 12 |
| **Model C：Graph + Recipe（主要模型）** | 圖特徵 + 操作 one-hot | 152 |
| C − Path / C − Fan-out | Model C 拿掉路徑類／扇出類特徵 | 消融用 |
| C − designID（僅 Set 1，對照組） | 操作 one-hot + 「電路編號」one-hot | 見下方說明 |

## 資料切分

| 切分 | 訓練 | 測試 | 回答的問題 |
|---|---|---|---|
| Set 1 | 27 個電路 × 1000 組流程 | 同樣 27 個電路 × 另外 500 組沒看過的流程 | 已知電路上，預測新流程 |
| Set 2 | 18 個電路 × 1500 組流程 | 9 個**沒看過**的電路 × 1500 組流程 | 能否泛化到未見電路 |

訓練資料包含課程切分的 train 和 val。

## 對照實驗

| 編號 | 比較 | 改變的部分 | 固定的部分 |
|---|---|---|---|
| E1（主要） | Model A vs Model C | 是否加入圖特徵 | Recipe、模型、資料切分 |
| E2（主要） | Model B vs Model C | 是否加入 Recipe 特徵 | 圖特徵、模型、資料切分 |
| E3 | C − Path vs C | 是否使用路徑特徵 | 其他輸入特徵 |
| E4 | C − Fan-out vs C | 是否使用扇出特徵 | 其他輸入特徵 |

## 指標

- **R²、MAE**：在全部測試樣本上計算，取 log 尺度。
- **電路內 Spearman**：同一個電路內，模型對 1500（或 500）組流程的預測排序和真實排序的相關係數，代表「能不能替某個電路挑出較好的流程」。
- **電路間 R²**：僅 Set 2。比較每個電路的平均預測和平均真值。

初始圖特徵對同一個電路的所有流程都相同，所以**只能解釋電路之間的差異**；同一個電路內、不同流程之間的差異只能靠 Recipe。這就是 R² 和電路內 Spearman 要分開看的原因。

## 執行方式

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python dataset_tools/check_data.py     # 課程提供的資料檢查
python -m graphrec.graph_features      # 1–3：讀資料、算 12 個圖特徵 → outputs/features.csv
python -m graphrec.rq_study            # 3–8：one-hot、Model A/B/C、Set 1/2、E1–E4、表格與圖（約 1 分鐘）
python -m graphrec.rq_study --loo      # 選用：加跑 leave-one-design-out（較慢）
```

展示網頁：

```bash
python -m graphrec.export_web          # 重新訓練 A/B/C、核對分數 → web/data.json
python -m graphrec.build_site          # → docs/index.html（單一檔案，可用 GitHub Pages 的 /docs 發布）
```

輸出位置：`outputs/rq/`。

| 檔案 | 內容 |
|---|---|
| `models.csv` | 所有模型 × 切分 × 指標 |
| `experiments_E1_E4.csv` | E1–E4 的差值 |
| `feature_analysis_design_level.csv` | 特徵相關、重要性、增益 |
| `figures/*.png` | 比較圖 |

## 結果

### Model A / B / C

R²，log 尺度；括號內是電路內 Spearman。

| 模型 | Set 1 Area | Set 1 Delay | Set 2 Area | Set 2 Delay |
|---|---|---|---|---|
| A Recipe-only | 0.000（0.28） | 0.000（0.04） | −33.6（0.27） | −6.13（0.00） |
| B Graph-only | 0.996（0） | 0.913（0） | 0.842（0） | 0.164（0） |
| **C Graph + Recipe** | **0.996（0.28）** | **0.913（0.04）** | **0.843（0.27）** | **0.163（0.00）** |
| C − Path | 0.995 | 0.803 | 0.863 | −4.24 |
| C − Fan-out | 0.993 | 0.808 | 0.870 | −1.02 |
| C − designID（對照） | 0.999 | 0.977 | — | — |

### E1–E4（比較模型減去基準模型的 R² 差）

| 實驗 | Set 1 Area | Set 1 Delay | Set 2 Area | Set 2 Delay |
|---|---|---|---|---|
| E1 加入圖特徵（A → C） | +0.995 | +0.913 | +34.4 | +6.29 |
| E2 加入 Recipe（B → C） | 0.000；電路內 ρ +0.28 | 0.000；電路內 ρ +0.04 | 0.000；電路內 ρ +0.27 | 0.000；電路內 ρ 0.00 |
| E3 加入路徑特徵 | 0.000 | **+0.110** | −0.019 | **+4.40** |
| E4 加入扇出特徵 | +0.003 | **+0.105** | −0.027 | **+1.18** |

![models](outputs/rq/figures/models_by_split.png)
![E1-E4](outputs/rq/figures/experiments_delta_r2.png)
![features](outputs/rq/figures/feature_importance.png)
![correlation](outputs/rq/figures/feature_correlation_heatmap.png)

## 結論

**H1 部分支持：能有效預測 Area，但對未見電路的 Delay 預測能力有限。**
- Model B 預測 Area 的效果很好：Set 1 R² = 0.996，Set 2 R² = 0.84。
- 預測 Delay 時，Set 1 R² = 0.91，但 Set 2 只有 0.16。

**H2 部分支持：面積有幫助，延遲沒有。**
- E1：只用 Recipe，完全無法預測電路的量級（Set 2 R² = −34）；加入圖特徵後才能預測。
- E2：加入 Recipe 幾乎不改變 R²，但讓模型能排序同一個電路內的流程（Area 電路內 ρ 從 0 提升到 0.28）。
- Delay 加入 Recipe 沒有進步（Set 2 電路內 ρ ≈ 0）；Area 的 0.27 是 9 個電路的平均，其中 5 個約 0.5，另外 4 個接近 0。
- Model C 的 Set 2 R² 與 Model B 相當，Area 排序與 Model A 相同，因此結合後並未全面優於單一模型。
- 圖結構決定「量級」，合成流程只幫助排序「同一個電路內的 Area」。線性模型把兩者直接相加，所以對每個電路都推薦相同的流程順序。

**H3 獲得支持，但限於目前的線性模型與資料切分。**
- **Area**：只靠規模特徵就足夠，加入路徑或扇出沒有幫助（E3、E4 的增益 ≈ 0）。
- **Delay**：拿掉路徑特徵或扇出特徵，R² 都會明顯下降。Set 1 各降約 0.11；Set 2 分別降 4.4 和 1.2。
- 電路層的分析結果一致：控制規模後，最長路徑和 Depth P95 與 Delay 顯著相關（偏 ρ = 0.62 / 0.61，檢定自由度 24，BH 校正後 q = 0.005）；Model B 中 Delay 權重最大的是扇出標準差和最長路徑。

## 失敗分析與限制

**Set 2 的 Delay 平方誤差有 83% 來自 aes_xcrypt（log 尺度、每個電路取平均後計算；以全部樣本計算為 74%）。**
- 它的實際 Delay 約為預測的 8 倍。
- 電路間 R²：全部 9 個電路為 0.18；拿掉 aes_xcrypt 為 0.79；拿掉 wb_conmax 則為 −1.01。9 個電路太少，分數對單一電路很敏感，主要結果仍保留全部電路。

**Set 2 是「往更大電路外插」的切分。**
- 9 個測試電路剛好是 27 個電路中最大的 9 個：訓練電路最多約 3 萬個節點，測試電路從 4.6 萬到 14 萬個節點。
- 扇出標準差在測試電路上最遠超出訓練分布 10 個標準差。
- 第一版用原始扇出值，線性模型外插失控，Set 2 的 Delay R² = −28。
- **改成 log 尺度（與節點數、最大扇出一致）後恢復到 0.16。這個轉換是在看到 Set 2 失敗之後才做的，特此揭露。**

**交叉驗證必須分組。**
- 第一版用樣本層級的 CV 選正則化強度。同一個電路的樣本同時出現在 CV 的訓練和驗證中，選出的正則化太弱，圖特徵因此過擬合。
- 改成 GroupKFold：Set 2 按電路分組，Set 1 按流程分組。

**Set 1 中，圖特徵兼具「電路指紋」的作用。**
- 對照組 C − designID 只用電路編號，Delay R² 反而更高（0.977 vs 0.913）。
- 也就是說，在已知電路上，圖特徵的好處大部分可以用「認得是哪個電路」來解釋。圖結構的價值要搭配 Set 2（未見電路）判斷，但 Set 2 同時包含規模外插。

**電路內的 Delay 排序幾乎預測不出來。**
- 電路內 ρ ≈ 0.04 或 0，但每個電路內 Delay 的變異係數中位數約 15%。
- 線性的 one-hot 無法捕捉操作順序之間的交互作用，以及「流程效果因電路而異」的現象。這是本研究最主要的未解問題。
- 可行方向：非線性模型（GBDT、MLP）、序列模型、Graph × Recipe 交互特徵。

**其他限制**
- 只有 27 個電路，Set 2 的測試電路只有 9 個，結果對個別電路很敏感。
- 只使用初始 AIG，沒有用中間步驟的圖。

## 延伸（選做）

- [graphrec/recommend.py](graphrec/recommend.py)、[graphrec/run_all.py](graphrec/run_all.py)：以圖相似度做 kNN 流程推薦的早期實驗，結果是部分成功。

## 來源與授權

- 資料：OpenABC-D（Chowdhury et al., 2021，[arXiv:2110.11292](https://arxiv.org/abs/2110.11292)，[Zenodo 6399454](https://zenodo.org/records/6399454)）。
- `dataset_tools/`、`openabc_data/`、`docs/`、`tests/` 由課程提供，詳見 [CREDITS.md](CREDITS.md)；課程原始說明見 [docs/COURSE_README.md](docs/COURSE_README.md)。
- `graphrec/` 為本組撰寫。研究問題、假設與實驗設計由組員提出；使用 Claude（Anthropic）、ChatGPT（OpenAI）、Gemini（Google）協助分析程式、網頁、簡報與講稿的撰寫和檢查。
- 所有圖表由本組程式自行產生。
