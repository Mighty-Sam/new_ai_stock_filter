# 台股均線回踩選股

依均線回踩條件掃描台股上市 + 上櫃個股，繪製 K 線圖，並透過 **Telegram Bot** 推播結果。

> **預設推播只剩「高檔收斂｜高勝率組合」**（2026-12-24 起）：它是目前唯一在保留期（2017/6–2020，從未用於設計）
> 仍為正的策略——扣成本 PF 1.55、勝率 38%、每筆 +2.4%（2021–2026 兩段 PF 1.31～1.63），但未達 PF 2.0，獲利集中在少數大漲股。
> 吃貨突破在保留期 PF 0.98（未通過）；其他策略尚未做扣成本 + 保留期驗證。
> 跑回全部策略：`main.py --all-strategies`（下方各 `--skip-*` 只在此模式有作用）。
>
> **另外推播「三重底回踩｜登記版」**（2026-12-24 起，接在高檔收斂之後）：60 天底部 ≤ 35% + 三個底 → 突破 → 回踩 ≥ 8% → 收盤再突破，
> 隔天開盤買、停損回踩低點、持有 20 個交易日。保留期 2017-03～2021-12 扣成本 PF 2.04（通過預先登記），
> 但 2010～2017 PF 0.43（大盤不漲時失效），見 `data/prereg_base_retest_*.md`。推播列今日訊號與觀察名單，並標記「打底量縮」（未驗證，只做記錄）。
> 實作：`src/screener/base_retest.py`；單獨跑：`scripts/scan_base_retest.py`；略過：`main.py --skip-base-retest`。

## 選股條件

1. **漲幅**：最近 20 根 K 棒內 `(最高 - 最低) / 最低 > 10%`
2. **均線回踩**：
   - 5MA 下穿 10MA
   - 5MA 在 10MA 下方整理 3～10 根
   - 5MA 上穿 10MA，上穿當天起至第 5 根內出現回踩 K 棒
   - 回踩 K 棒最低價在 MA5 或 MA10 的 ±1% 以內
3. **多頭排列**：MA20 > MA60 > MA120
4. **量能**：當日成交量 > 500 張

**Telegram 推播（優化後，2026-06-01 回測衍生）**：在 v1 通過的 A+B 中再篩選 — A 級全收；B 級需 20K 漲幅 ≤30%、量比 ≥1.0×、距 20 日高 ≥3%；MA10 回踩另需量比 ≥1.2×。詳見 `src/screener/optimized_filter.py`。還原全部 A+B：`--legacy-v1-all`。

### A 級第二通道（縮幅回踩）

在**完整通過 v1** 的前提下，若符合下列條件亦給予 **A 級**（與 v2 嚴選並列，任一即 A）：

- **20K 漲幅 ≤ 30%**（超過則即使 v2/縮幅回踩達標亦降為 B 級）

1. 最近 **50** 根 K 棒漲幅 > **15%**
2. **或** 進場型態二擇一：
   - 下影線 > 實體，且低點碰到 MA5 / MA10 / MA20（±1%）
   - 跳空開高 ≥2% + 小十字/紡錘（實體 ≤ 全幅 30%）+ 平盤預判次日 MA5 > MA10
3. MA20 趨勢向上（今日 MA20 > 10 根前 MA20）
4. 最近 **10** 根 K 棒振幅 < **12%**

實作：`src/screener/strategy_consolidation.py`；分級：`src/screener/grading.py`。

### 推播籌碼欄位（三大法人）

每日推播的個股摘要與 K 線圖 caption 可附法人籌碼（需 `FINMIND_TOKEN`）：

- 最近一個已公布交易日：外資 / 投信 / 自營商淨買超（張）
- 近 5 日合計淨買超、連續買超天數

GitHub Actions 排程為台灣 **17:00**，當日籌碼通常尚未公布，欄位日期多為**前一交易日**。資料來源：FinMind `TaiwanStockInstitutionalInvestorsBuySellWide`。

## 快速開始

### 1. 安裝

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# 編輯 .env 填入憑證
```

### 2. 環境變數

| 變數 | 必填 | 說明 |
|------|------|------|
| `TELEGRAM_BOT_TOKEN` | 是 | Telegram Bot Token（向 [@BotFather](https://t.me/BotFather) 申請） |
| `TELEGRAM_CHAT_ID` | 是 | 您的 Chat ID（個人或群組） |
| `FINMIND_TOKEN` | 建議 | FinMind API Token，加速資料抓取 |

#### 取得 Telegram Chat ID

1. 在 Telegram 搜尋並對您的 Bot 傳送任意訊息
2. 瀏覽器開啟：`https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates`
3. 在回應 JSON 中找到 `"chat":{"id": 123456789}`，即為 `TELEGRAM_CHAT_ID`

### 3. 本地執行

```bash
# 建議使用 venv 內的 Python 3.11
.venv/bin/python3.11 main.py --dry-run

# 限制 50 檔測試
.venv/bin/python3.11 main.py --dry-run --limit 50

# 正式執行 + Telegram 推播（優化版雙則）
.venv/bin/python3.11 main.py --skip-backtest

# 強制重跑 3 年歷史回測（離線分析，不進 Telegram）
.venv/bin/python3.11 main.py --refresh-backtest --dry-run
```

### 4. 單元測試

```bash
pytest tests/ -v
```

## macOS 本機排程（MacBook 每日 16:00）

使用 `launchd` 在**本機時區**每天下午 **16:00** 執行掃描並推播 Telegram。

```bash
# 安裝排程（需已設定 .env）
chmod +x scripts/install_mac_schedule.sh scripts/daily_scan.sh
./scripts/install_mac_schedule.sh install

# 立即測試一次
./scripts/install_mac_schedule.sh run-now

# 查看狀態 / 移除
./scripts/install_mac_schedule.sh status
./scripts/install_mac_schedule.sh uninstall
```

- 執行腳本：`scripts/daily_scan.sh`（`--skip-backtest --skip-theme`）
- 日誌目錄：`logs/`（含 `daily_scan_YYYYMMDD_HHMMSS.log`）
- **注意**：Mac 需保持開機或喚醒，且已登入使用者帳號，排程才會觸發

## GitHub Actions 排程（選用）

Workflow 檔：`.github/workflows/daily_scan.yml`

- **排程**：週日至週五 09:00 UTC（台灣時間 17:00；週六不跑）
- **手動觸發**：GitHub → Actions → Daily Stock Scan → Run workflow
- **前瞻累積**：Actions Cache 保存 `data/backtest_optimized.db`、`benchmark_0050.parquet`、`market_cap.json` 等

### 設定 GitHub Secrets

在 repo **Settings → Secrets and variables → Actions** 新增：

| Secret | 說明 |
|--------|------|
| `TELEGRAM_BOT_TOKEN` | Telegram Bot Token |
| `TELEGRAM_CHAT_ID` | 您的 Chat ID |
| `FINMIND_TOKEN` | FinMind API Token |

## 回測功能

每次掃描後自動：

1. **前瞻追蹤（A 級批次）**：第二則推播為「20 交易日前信號日」的 A 級 SL/TP 回測；CI 僅記錄/推播 A 級
2. **歷史回測**：近 3 年全市場信號回測（`--refresh-backtest` 離線用，**不進** Telegram 推播）

**報酬計算（每日排程 / Telegram 回測統計）：**
- 買入：信號日隔日開盤價
- 停損：**-10%**（當日 low 觸及）
- 停利：**+30%**（當日 high 觸及）
- 到期：最多持有 **20** 交易日，未觸發則第 20 日收盤賣出
- 同日同時觸及：保守先判停損
- 基準：0050 同區間報酬（alpha = 個股報酬 - 0050 報酬）

**輸出檔案：**
- `data/backtest_optimized.db` — 優化版前瞻追蹤 SQLite
- `data/backtest.db` — 舊版前瞻追蹤（已停用寫入）
- `data/backtest_summary.json` — 歷史回測摘要快取
- `data/backtest_trades.csv` — 歷史回測交易明細

**信號日固定持有期回測**（指定出場日，非 SL/TP 規則）：

```bash
.venv/bin/python3.11 scripts/analyze_signal_date_hold.py \
  --signal-date 2026-06-01 --exit-date 2026-06-18
```

輸出：`data/reports/signal_hold_YYYYMMDD_YYYYMMDD.{json,csv}`。詳見 `.cursor/skills/strategy1-signal-hold-analysis/SKILL.md`。

Telegram 摘要會顯示每檔 **產業** 與 **族群**。第二則為 20 交易日前 A 級信號的批次回測。

## 爆量價穩選股（每日預設推播）

與均線回踩、縮幅回踩 **完全獨立**；每日排程預設執行（第三則 Telegram）。

| 條件 | 門檻 |
|------|------|
| 量能 | 當日量 ≥ **4×** 前 **5** 日均量 **且** ≥ **4×** 前 **20** 日均量（均量不含當日） |
| 漲幅 | 當日 `(收盤−昨收)/昨收`，**0% ≤ 漲幅 < 3%** |
| 趨勢 | 收盤價 **> MA60** |
| 均線貼近 | 當日低點 ≤ **MA5 / MA10 / MA20** 中曾觸及的最高均線（容差 1% 略破下影） |
| 最低量 | ≥ **500 張**（500,000 股） |

```bash
# 測試（略過推播）
.venv/bin/python3.11 main.py --dry-run --limit 100 --skip-backtest

# 關閉爆量價穩掃描
.venv/bin/python3.11 main.py --skip-volume-surge
```

- K 線圖：`output/volume_surge/{股號}.png`
- 推播順序：均線回踩 → 前瞻回測 → 爆量價穩 → N漲W底假跌破 → **漲停量縮整理** →（選用）題材動能

## N漲W底假跌破選股（每日預設推播）

與其他策略完全獨立；每日排程預設執行（第四則 Telegram）。前波急漲後拉回，走出「假跌破」的 W 底，第二隻腳跌破第一隻腳低點但當日收盤又收復，視為主力洗盤而非真正破底。

| 條件 | 門檻 |
|------|------|
| 前波漲幅 | 最近 **50** 根 K 棒內，波段低點 → 波段高點漲幅介於 **20% ~ 45%**（回測顯示 45~50% 這段勝率/報酬明顯偏差，故收緊上限） |
| W 底 | 波段高點後第一腳（最低點）→ 反彈（須真正彈過第一腳低點）→ 今日第二腳 |
| 假跌破 | 今日低點 < 第一腳低點，但今日**收盤 ≥ 第一腳低點**，且跌破幅度 ≥ **2%**（避免只是碰一下的雜訊訊號） |
| 量能 | 今日成交量 ≥ **1000 張**（1,000,000 股） |
| 週線動能 | 週線 MA20 **連續 4 週**遞增（最新 5 個週值逐週上升；放寬至 2 週經回測驗證會拉低勝率與報酬） |
| 停利空間 | 訊號日收盤 → 停利目標（50K 次高點）距離 ≥ **5%**（不足者賺賠比太差，直接跳過） |

**回測規則：**
- 買入：訊號日隔日開盤價
- 停利：最近 **50** 根 K 棒的**次高點**（固定價位，非百分比）
- 停損：股價**收盤**跌破第二腳最低價（非盤中觸及）
- 同日同時觸及：保守先判停損；逾 **60** 交易日未觸發則強制收盤出場

```bash
# 測試（略過推播）
.venv/bin/python3.11 main.py --dry-run --limit 100 --skip-backtest

# 關閉 N漲W底假跌破掃描
.venv/bin/python3.11 main.py --skip-w-bottom

# 近 3 年歷史回測（24 小時快取）
.venv/bin/python3.11 scripts/run_w_bottom_backtest.py

# 強制重跑 / 測試用限制檔數
.venv/bin/python3.11 scripts/run_w_bottom_backtest.py --refresh --limit 50
```

- K 線圖：`output/w_bottom/{股號}.png`
- 輸出：`data/w_bottom_backtest_summary.json`、`data/w_bottom_backtest_trades.csv`
- 本階段**不含**獨立前瞻追蹤

## 漲停量縮整理選股（每日預設推播）

與其他策略完全獨立；每日排程預設執行（第五則 Telegram）。漲停後接連幾天量能逐日萎縮、股價守在漲停日區間內盤整，視為主力鎖籌/洗盤蓄勢的型態。型態橫跨 **4 根連續 K 棒**：最新一根為 day4（訊號日），漲停日為往回第 3 根（day1）。

| 條件 | 門檻 |
|------|------|
| day1 漲停 | 當日漲幅 `(收−昨收)/昨收` ≥ **9.5%**（近似，容忍分檔取整） |
| day1 趨勢 | 漲停日前 **5** 個交易日 MA20 嚴格逐日遞增 |
| day1 量能 | 漲停日成交量 ≥ **1000 張**（1,000,000 股；排除無漲停限制商品的假訊號） |
| day2 | **收陰線**（收盤 < 開盤）**且** 量 < **2×** day1 量 |
| day3 | 量 < day2 量 **且** 收盤 ≤ day1 最高 |
| day4 | 量 < day3 量 **且** 收盤 ≤ day1 最高 |
| day2/3/4 | 各收盤 ≥ day1 最低（守住漲停日低點） |

**回測規則：**
- 買入：訊號日（day4）隔日開盤價
- 停利：**進場價 +20%**（當日高點觸及；依進場價計算）
- 停損：股價**收盤**跌破 day1 最低價
- 同日同時觸及：保守先判停損；逾 **20** 交易日未觸發則強制收盤出場

```bash
# 測試（略過推播）
.venv/bin/python3.11 main.py --dry-run --limit 100 --skip-backtest

# 關閉漲停量縮整理掃描
.venv/bin/python3.11 main.py --skip-limit-up

# 近 3 年歷史回測（24 小時快取）
.venv/bin/python3.11 scripts/run_limit_up_contraction_backtest.py

# 強制重跑 / 測試用限制檔數
.venv/bin/python3.11 scripts/run_limit_up_contraction_backtest.py --refresh --limit 50
```

- K 線圖：`output/limit_up_contraction/{股號}.png`
- 輸出：`data/limit_up_contraction_backtest_summary.json`、`data/limit_up_contraction_backtest_trades.csv`
- 本階段**不含**獨立前瞻追蹤

## 強勢股長黑收復均線（SPR，每日預設推播，研究觀察用）

型態：**前段強勢上漲 → MA5/10/20 糾結 → 異常長黑 K 跌破三線 → 1～3 個交易日內收盤站回三線**。
實作：`src/screener/strong_pullback_recovery.py`；略過：`--skip-spr`。

| 階段 | 條件（全部為收盤後已知資料） |
|---|---|
| 前段強勢 | T0 前 50 根內，漲幅 ≥ 30% 的波段，高點距 T0 ≤ 10 根 |
| 均線糾結 | T0 **前一日** (max−min)(MA5, MA10, MA20) / 收盤 ≤ 5% |
| 異常長黑 | 收盤 < 開盤；實體 ≥ 前 20 日平均實體 1.8 倍；實體占振幅 ≥ 60%；收盤 < 當日 MA5/10/20 |
| 快速收復 | T+1～T+3 任一日**收盤**同時 > 當日 MA5/10/20（盤中突破不算）；次一交易日開盤起可交易 |
| 標的範圍 | 普通股、股價 ≥ 10、20 日均成交金額 ≥ 2,000 萬、20 日均量 ≥ 100 張、資料 ≥ 120 根 |

推播分三段：**Signal**（今日收復）、**T0 觀察**（今日長黑，待收復，分數滿分 80）、**近期訊號轉弱**（收復後 3 日內跌破 MA20 或 T0 低點）。
每檔附 100 分制評分與分級（A ≥ 80、B ≥ 65、C ≥ 50）、T0 量比與「量縮／放量長黑」標記、回踩參考價（MA5／MA10／T0 低點）與風險旗標。

**研究結論（tw-theme-radar `docs/pattern_spr_research.md`）**：事先登記的事件回測（2019-07～2026-09，扣成本、與同日隨機選股比較）**沒有顯示顯著優勢**；
量縮長黑（T0 量比 < 0.8）在三個期間都是最弱的一組。本策略僅供觀察，非買進訊號。此 repo 沒有新聞、處置與全額交割資料，這些事件風險一律視為未檢查。

## 高檔收斂洗盤（資安/PQC 優先，每日預設推播，觀察名單）

型態：**第一段上漲 → 高檔震盪收斂、洗盤量縮 → 回測 5 日線轉強（進場 A）或帶量突破（進場 B）**。
實作：`src/screener/high_base.py`；題材清單：`src/screener/cyber_pqc_universe.py`（人工維護的種子名單，請自行增刪）；略過：`--skip-high-base`。
型態掃描跑全市場，推播分「資安/PQC」與「其他族群同型態」兩段（後者最多 10 檔）。

| 條件 | 量化方式（皆為收盤後已知資料） |
|---|---|
| 第一段上漲 | 整理區起點 P 是往前 60 根的最高價；P 往前 60 根最低價 → P 最高價漲幅 ≥ **40%** |
| 高檔震盪 | P 之後不再創高，整理 **10～25** 根；整理區最低點守住當日 MA60 |
| 振幅收斂、低點墊高 | 整理區切前後兩半：後半振幅 < 前半 × 0.8，後半最低 > 前半最低 |
| 均線糾結 / 季線上彎 | 最後 8 根內曾有 (MA5/10/20 最大−最小)/收盤 ≤ 3%；MA60 高於 5 根前 |
| 整理期間量縮 | 整理區內**下跌日平均量 < 上漲日平均量**（普鴻的整理區總量其實比上漲段大，字面的「量縮」不成立） |
| 流動性 | 20 日均量 ≥ 300 張（原策略未訂，只擋冷門股） |

| 進場 | 規則 | 停損 |
|---|---|---|
| A 回測轉強 | 回測日低點 ≤ MA5×1.01 且收盤 ≥ MA5；隔日收盤 > 回測日收盤且 > MA5 → **當日收盤買進** | 回測日低點 |
| B 帶量突破 | 收盤 > 整理區頂（最高收盤）、量 ≥ 前 5 日均量 2 倍、漲幅 ≥ 3% → **隔日開盤買進**，一字漲停放棄 | 突破 K 低點（備選：整理區中線） |
| 觀察 | 今日即為回測日 → 明日收盤轉強即成立進場 A | 今日低點 |

- **出場**：收盤跌破停損全出；收盤跌破 MA5 先賣一半；收盤跌破 MA10 全出（回測另設最長持有 60 交易日）
- **不碰**：連續 3 根以上漲停（型態層）；處置中（TWSE/TPEX openapi）、本益比 > 同業中位數 2 倍（每日掃描才檢查，回測無歷史資料）
- **題材層**：月營收年增 ≤ 15% 的題材股移到「其他族群」；資安/PQC 當日轉強（漲 ≥ 2% 且站上 MA5/10/20）≥ 2 檔 → 族群共振加分
- 普鴻範例：12/2 收 93.1 低於 12/1 的 93.2，依文字規則不算轉強；程式在 12/3 觸發 A+B（收 96.7、停損 87.0），到 12/18 帳面約 +111%，尚未出場

**回測結論（全市場，扣成本 0.585%/趟）**：推播標示為觀察名單，非買進訊號。

| 設定 | 2023/12–2026/12（樣本內） | 2021–2023/12（樣本外） |
|---|---|---|
| 原始規則（A/B/A+B，MA10 出清） | n=543，勝率 28.5%，扣成本 +0.01%，PF 1.21 | n=531，勝率 27.7%，扣成本 −0.00%，PF 1.24 |
| 只做 A+B，MA20 出清 | n=105，勝率 40.0%，扣成本 +1.75%，PF 1.60 | n=103，勝率 32.0%，扣成本 −0.15%，PF 1.10 |
| 只做 A+B，MA10 出清 | n=105，勝率 37.1%，扣成本 +1.35%，PF 1.53 | n=104，勝率 27.9%，扣成本 −0.19%，PF 1.10 |

- 只做 A+B、改 MA20 是看過樣本內結果才挑的，樣本外沒有延續
- 兩段期間都成立的只有「A 類收盤站上整理區頂」（勝率 36% / 34%，未站上 26% / 26%）
- 2022 空頭年所有設定都虧損；獲利集中在少數大漲股（樣本內拿掉前 10 筆後平均為負）
- 股票清單只含目前仍上市櫃的股票，有存活者偏差；資安/PQC 題材股兩段合計約 10 筆，無法驗證題材層

**🎯 高勝率組合（推播標示，仍是觀察名單）**：訊號日收盤離停損價 ≥ **8%**（多半是當天大漲、收盤遠離回測低點的強勢日），出場改為：

1. 停利價 = 買價 + **1.5** ×（買價 − 停損價）；盤中碰到先賣一半（開盤跳過停利價則以開盤價成交）
2. 賣一半之前**只看停損**（盤中跌破即全出，不看 MA5 / MA10）
3. 賣一半之後，剩下的收盤跌破 MA10 出（盤中破停損也出）
4. 買進隔天（還沒賣一半）：開盤比前一天收盤低 ≥ **2%** → 開盤停損；收黑 K 且實體 ≥ 前一天收盤 **3%** → 收盤停損

| 設定 | 2023/12–2026/12 | 2021–2023/12 |
|---|---|---|
| 原始規則 | n=543，勝率 28.5%，扣成本 +0.01%，PF 1.21 | n=531，勝率 27.7%，扣成本 −0.00%，PF 1.24 |
| 不含第 4 條（`--min-risk 8 --half-tp 1.5`） | n=174，勝率 50.0%，扣成本 +2.95%，PF 1.61 | n=130，勝率 43.8%，扣成本 +1.73%，PF 1.36 |
| 高勝率組合（`--high-win`，含第 4 條） | n=179，勝率 43.0%，扣成本 +3.03%，PF 1.86 | n=131，勝率 39.7%，扣成本 +2.06%，PF 1.53 |

- 2021–2026 每一年 PF 都 > 1（含第 4 條：2021 1.49、2022 1.64、2023 1.54、2024 1.50、2025 2.11、2026 2.04）
- 第 4 條讓虧損單平均從約 −11.5% 縮到約 −8%，PF 提高，但會洗掉部分原本會賺的交易，勝率降 4～7 個百分點
- 停損距離門檻、「賣半前只看停損」、第 4 條都是看過兩段資料才定的，不是事前設定，可信度要打折
- 盤中停損假設能在停損價成交，跌停鎖死時會更差
- 推播：符合的個股排在最前面，標「🎯高勝率組合」並附 1.5R 停利價與明日開盤停損價（以收盤估；進場 B 依隔日開盤價重算）

```bash
# 全市場近 3 年回測（24 小時快取；--with-revenue 會補當時已公布的月營收年增並分組）
.venv/bin/python3.11 scripts/run_high_base_backtest.py --refresh --with-revenue

# 只做 A+B 同日、跌破 MA20 出清；指定區間做樣本外驗證（輸出檔名會帶設定與區間）
.venv/bin/python3.11 scripts/run_high_base_backtest.py --entry-kinds A+B --trail-ma ma20
.venv/bin/python3.11 scripts/run_high_base_backtest.py --from 2021-01-01 --to 2023-12-21

# 高勝率組合：停損距離 ≥ 8%、1.5R 先賣一半、隔天開低/大黑 K 停損（也可分開用 --min-risk 8 --half-tp 1.5 --early-exit）
.venv/bin/python3.11 scripts/run_high_base_backtest.py --high-win

# 只回測題材清單 / 指定股號
.venv/bin/python3.11 scripts/run_high_base_backtest.py --theme-only
.venv/bin/python3.11 scripts/run_high_base_backtest.py --codes 6590,7765
```

- K 線圖：`output/high_base/{股號}.png`
- 輸出：`data/high_base_backtest_summary.json`、`data/high_base_backtest_trades.csv`

## 量增價平吃貨 → 放量突破（每日預設推播，觀察名單）

型態（以 4198 欣大健康 2026/11/16～12/7 為原型）：**冷門股連續多日放量數倍到上百倍、股價卻壓在窄幅箱型 → 之後收盤放量突破箱頂**。
實作：`src/screener/accumulation.py`；回測：`src/backtest/accumulation_backtest.py`；略過：`--skip-accumulation`。

| 條件 | 量化方式（吃貨訊號日 T，皆為收盤後已知資料） |
|---|---|
| 連續放量 | 近 10 日均量 ≥ 前 60 日均量 × **5**，且 10 天中至少 **8** 天單日量 ≥ 前 60 日均量 × 3（排除單日爆量） |
| 價平窄幅 | 10 日收盤漲跌 ±**8%** 內、10 日最高／最低 − 1 ≤ **15%** |
| 流動性 | 近 10 日均量 ≥ 200 張 |
| 突破（推播 🔥） | 吃貨訊號後 **20** 根內，收盤 > 箱頂且當日量 ≥ 前 60 日均量 × 3 → **隔日開盤買進**，一字漲停放棄；等待期間出現新吃貨訊號就改用新箱型 |
| 吃貨中（推播 👀） | 有吃貨訊號、尚未突破（只列文字） |

- **出場（推播採用，回測 `--half-tp 1.5`）**：盤中跌破停損價（箱底 −3%）全出；盤中碰 1.5R（買價 + 1.5 ×（買價 − 停損價））先賣一半，賣半前只看停損；剩下一半收盤跌破 MA10 出場；最長持有 60 交易日
- 原本出場（回測預設）：收盤跌破箱底 −3% 停損；收盤曾漲 15% 後，收盤跌破 MA10 出場；最長持有 40 交易日
- 推播與回測共用同一套突破判斷（`accumulation_state` / `is_breakout`），回測 254 筆突破進場逐筆核對一致

**回測結論（全市場 2021/12–2026/12，扣成本 0.585%/趟）**：推播標示為觀察名單，非買進訊號。

| 設定 | 筆數 | 勝率 | 扣成本均報酬 | 中位數 | PF |
|---|---|---|---|---|---|
| 吃貨訊號隔日進場 | 613 | 40.1% | +1.05% | −4.16% | 1.36 |
| 加 MA60 不往下 | 571 | 40.1% | +0.93% | −4.26% | 1.33 |
| **吃貨後放量突破進場（推播用）** | **251** | **56.2%** | **+2.63%** | **+2.21%** | **1.62** |
| 對照組：任何窄幅箱型放量突破（不要求吃貨） | 12,243 | 45.1% | +0.08% | −1.96% | 1.11 |

- 突破進場各年：2022 −0.1%、2023 +3.8%、2024 +5.5%、2025 +0.7%、2026 −0.3%；每年都比對照組好，但 2022、2025、2026 約打平
- 與對照組差 +2.56%/筆（t=2.22，bootstrap 95% CI +0.31%～+4.88%）；試過多種變體才定案，可信度要打折；拿掉最好 10 筆後平均（未扣成本）從 +3.22% 降到 +0.97%
- MA60 不往下的過濾沒有幫助（MA60 往下的 48 筆反而較好），推播不採用

**進場過濾（`--entry-filters`，推播只提醒、不過濾）**：不追高＝隔日開盤高於箱頂 > **8%** 不買；不追爆量＝突破日量 > 吃貨窗口均量 **4×** 不買。

| 設定 | 筆數 | 勝率 | 扣成本均報酬 | 中位數 | PF |
|---|---|---|---|---|---|
| 吃貨後放量突破 | 252 | 56.0% | +2.61% | +2.27% | 1.62 |
| + 不追高 | 212 | 57.5% | +3.04% | +2.57% | 1.81 |
| + 不追爆量 | 221 | 57.0% | +2.93% | +2.61% | 1.69 |
| + 兩者 | 189 | 57.1% | +3.00% | +2.53% | 1.79 |
| 對照組 | 12,260 | 45.1% | +0.07% | −1.96% | 1.10 |
| 對照組 + 兩者 | 4,205 | 48.7% | +1.16% | −0.36% | 1.34 |

- 加兩者後各年皆正（2022 +0.3%、2023 +4.5%、2024 +3.7%、2025 +3.0%、2026 +2.5%），但被濾掉的 63 筆本身仍平均 +1.45%、勝率 52%
- 對照組同樣改善 → 是一般突破的通則而非吃貨特有；加過濾後吃貨 vs 對照組差 +1.84%/筆（t=1.52，95% CI −0.58%～+4.22%）不再顯著
- 門檻是看同一批交易後訂的，因此推播只列「不追價」與爆量警示，不改變入選條件

**出場：1.5R 先賣一半（`--compare-exit`，突破進場；勝率、PF 未扣成本）**

| 出場 | 2023/12–2026 | 2021–2023 | 近 5 年 2021/12–2026/12 |
|---|---|---|---|
| 原本出場 | n=106，勝率 51.9%，扣成本 +3.23%，PF 1.62 | n=172，勝率 55.2%，扣成本 +1.60%，PF 1.46 | n=252，勝率 55.6%，扣成本 +2.56%，PF 1.61 |
| **1.5R 先賣一半（推播用）** | n=107，勝率 51.4%，扣成本 **+3.51%**，PF 1.62 | n=172，勝率 54.1%，扣成本 **+2.57%**，PF **1.54** | n=253，勝率 53.8%，扣成本 **+3.28%**，PF **1.65** |

- 拿掉每段最賺的 10 筆後，平均（未扣成本）由原本的 −0.9% / −0.3% 變成 +0.7% / +0.7%：比較不靠少數大漲股
- 各年：2021 −1.0%、2022 +0.0%、2025 +0.1% 仍約打平；PF 沒有因此到 2
- 試過但沒採用（兩段期間）：加「買進隔天開低 ≥ 2% 或收黑 K 實體 ≥ 3% 停損」近期 PF 1.62 → 1.45；停損改成突破日低點或箱頂 −3%（停損距離約 16% → 6%），被洗掉的單暴增，PF 掉到 1.0～1.4
- 股票清單只含目前仍上市櫃的股票，有存活者偏差

```bash
# 全市場近 5 年回測（--compare：4 種規則組合；--control：突破進場 vs 對照組；同一次讀資料）
.venv/bin/python3.11 scripts/run_accumulation_backtest.py --compare
.venv/bin/python3.11 scripts/run_accumulation_backtest.py --control
.venv/bin/python3.11 scripts/run_accumulation_backtest.py --entry-filters  # 不追高 / 不追爆量 × 吃貨 / 對照組

# 出場比較：原本出場 vs 1.5R 先賣一半（推播用）；或單跑 1.5R 出場
.venv/bin/python3.11 scripts/run_accumulation_backtest.py --compare-exit
.venv/bin/python3.11 scripts/run_accumulation_backtest.py --breakout --half-tp 1.5

# 單一變體 / 指定股號（子集合結果另存 *_subset，不覆蓋全市場結果）
.venv/bin/python3.11 scripts/run_accumulation_backtest.py --breakout
.venv/bin/python3.11 scripts/run_accumulation_backtest.py --codes 4198 --breakout

# 印出今日推播內容（不推播）
.venv/bin/python3.11 scripts/run_accumulation_backtest.py --scan
```

- K 線圖（只畫今日突破）：`output/accumulation/{股號}.png`
- 輸出：`data/accumulation_backtest_summary[_設定].json`、`data/accumulation_backtest_trades[_設定].csv`
- 回測會檢查價格快取是否涵蓋回測起點：每日掃描只抓約 200 天並覆寫快取，不足時回測會繞過快取重抓並寫回

## 型態相似度比對（以圖搜圖，`--all-strategies` 才推播，觀察名單）

把記下來的「起爆點樣板」（某檔股票截至起漲前一天的最近 **60** 根日 K）存起來，每天拿全市場每檔最新 60 根去比，列出最像的前 10 檔，附「樣板 vs 命中股」對照圖。
實作：`src/screener/pattern_match.py`；回測：`src/backtest/pattern_match_backtest.py`；樣板：`data/pattern_templates.json`（進 git）；略過：`--skip-pattern`。

| 特徵（皆為截止日收盤後已知資料） | 比法 |
|---|---|
| 價格形狀：log(收盤) z 標準化 | Pearson 相關（負相關算 0），權重 35% |
| 量能形狀：log(5 日均量) z 標準化（單日量太跳，先平滑） | Pearson 相關，權重 20% |
| 均線糾結曲線：每日 max(MA5/20/60) / min − 1 | exp(−平均差 / 6%)，權重 25% |
| 窗口振幅、截止日距窗口高點、MA60 近 20 日斜率 | exp(−平均標準化差)，權重 20% |

- 分數 0～100；股價、成交量整體放大縮小不影響分數。門檻 **65 分**（全市場流動股票日中約前 0.2%），近 20 日均量 ≥ 200 張
- 每日推播只用**啟用**的樣板；新樣板建議先 `--add ... --disabled`，回測有效再 `--enable`

```bash
.venv/bin/python3.11 scripts/run_pattern_match.py --add 4722 2025-08-08 --note 國精化   # 截止日用起漲前一天
.venv/bin/python3.11 scripts/run_pattern_match.py --list
.venv/bin/python3.11 scripts/run_pattern_match.py --disable 6175@2026-04-07           # 不進推播，仍可回測
.venv/bin/python3.11 scripts/run_pattern_match.py --backtest --from 2021-01-01 --to 2023-12-21 --min-score 65
.venv/bin/python3.11 scripts/run_pattern_match.py --backtest --template 4722@2025-08-08 --cache-only
.venv/bin/python3.11 scripts/run_pattern_match.py --scan                                # 印出今日推播內容
```

**回測規則**：命中隔日開盤買、看固定 20 / 40 日報酬與 40 日內最大漲幅（不模擬停損、未扣成本）；同檔命中後 20 根不重複計；
樣板股自己前後 60 根不算；**所有股票在樣板期間（截止日前 60 根～後 40 根）都不算、基準也排除**——樣板是因為之後大漲才被挑中，
同期其他股票會搭上同一波行情（未排除前，6175 樣板附近的命中 20 日均 +5.5%，其餘只有 +0.6%）。分數分層每層各自偵測。

**目前兩個樣板（≥ 65 分 vs 同流動性所有股票日）**

| 樣板 | 2019–2020（保留期） | 2021–2023 | 2023/12–2026 |
|---|---|---|---|
| **4722 國精化 2025/8/8（啟用）** | n=147，40 日 +4.1% vs +4.1%、20 日 +0.8% vs +2.0% | n=188，40 日 **+5.1%** vs +2.7%、≥30% 大漲 18.6% vs 13.6% | n=140，40 日 **+5.4%** vs +1.6%、≥30% 大漲 20.9% vs 16.5% |
| 6175 立敦 2026/4/7（停用） | ≥65：n=132，20 日 +1.4% vs +2.0% | ≥60：n=1325，20 日 +0.3% vs +1.2%、40 日 −0.1% | ≥60：n=1150，20 日 +0.4% vs −0.3%、40 日 −1.5% |

- 4722 樣板 2 段勝過基準、保留期持平；2021–2023 分數越高越好（60～65 → ≥75：20 日 +2.6% → +8.5%，n=6），近期與保留期則不明顯 → **證據偏弱**
- 兩個樣板本身並不像（互比 19 分）：6175 的 60 根是從一月高點一路整理下來（距高點 −24%、MA60 下彎），4722 是貼近高點整理（−8%、MA60 上彎）
- 樣板是事後挑的、只有 2 個，結論很容易被少數行情左右；股票清單只含目前仍上市櫃的股票，有存活者偏差

## 低位題材動能選股（選用，預設關閉）

與均線回踩分開掃描；需 `--enable-theme` 才會推播（在漲停量縮整理之後）。

| 條件 | 門檻 |
|------|------|
| 低位階 | 收盤價 ≤ **80** 元 |
| 小市值 | 市值 < **300** 億（TWSE/TPEX 公開資料） |
| 籌碼集中 | 董監持股 ≥ **25%**（TWSE 公開資料） |
| 動能 / 題材 | 20 日漲幅 ≥ **12%** |
| 突破量能 | 量比 > **1.5×**（20 日均量）且收盤突破 20 日高 |
| 熱門產業 | 候選股依產業密度 + 漲幅動態排名，取前 **5** 名產業 |

```bash
# 啟用題材動能推播
.venv/bin/python3.11 main.py --enable-theme

# 測試
.venv/bin/python3.11 main.py --dry-run --limit 100 --skip-backtest
```

- K 線圖：`output/theme/{股號}.png`
- 快取：`data/market_cap.json`、`data/shareholding.json`（7 天 TTL）
- 本階段**不含**獨立前瞻追蹤 / 歷史回測

## 止損/止盈組合回測

獨立腳本，沿用相同選股信號池，對 **3×3 = 9 種** 止損/止盈組合進行近 3 年回測：

| 止損 | 止盈 |
|------|------|
| 上穿均價（golden_cross 當日 `(MA5+MA10)/2`） | +10% |
| -5% | +20% |
| -10% | +30% |

**規則：**
- 買入：信號日隔日開盤價
- 逐日檢查：保守先判止損（同日觸及 SL/TP 以止損為準）
- 強制平倉：第 20 交易日收盤（若未觸發 SL/TP）

```bash
# 執行回測（24 小時快取）
.venv/bin/python3.11 scripts/run_sl_tp_backtest.py

# 強制重跑
.venv/bin/python3.11 scripts/run_sl_tp_backtest.py --refresh

# 測試用：限制 50 檔
.venv/bin/python3.11 scripts/run_sl_tp_backtest.py --limit 50 --refresh
```

**輸出：**
- `data/sl_tp_backtest_summary.json` — 9 組合勝率、均報酬、Profit Factor、盈虧比
- `data/sl_tp_backtest_trades.csv` — 每筆交易明細

## 策略 v2 與參數網格回測

**v1**（`main.py` 每日掃描）維持不變。**v2** 為更嚴格選股 + 優化 SL/TP，僅供回測分析。

### v2 選股條件（在 v1 基礎上）

- 20K 漲幅 > **15%**（v1 為 10%）
- 收盤站回 **回踩均線** 上方（MA5 或 MA10）
- **MA5 > MA10**、**收盤 > MA20**、**MA20 斜率 > 0**
- 信號日成交量 > **5 日均量 × 1.2**（且 > 500 張）
- 上穿後 **3 日內** 回踩（v1 為 5 日）

### v2 SL/TP

| 止損 | 止盈 | 持有 |
|------|------|------|
| -10% | +25% / +30% | 20 / 30 日 |
| 上穿日最低價 | | |
| 上穿均價（進場日不判止損） | | |

進場時機網格：**隔日開盤** / **信號日收盤**。整理期下限網格：**3 / 5 / 6** 根。

```bash
# 近 1 年參數網格（72 組合，24 小時快取）
.venv/bin/python3.11 scripts/run_strategy_grid.py --years 1

# 強制重跑
.venv/bin/python3.11 scripts/run_strategy_grid.py --years 1 --refresh

# 測試：限制 50 檔
.venv/bin/python3.11 scripts/run_strategy_grid.py --limit 50 --refresh
```

**輸出：**
- `data/strategy_grid_summary.json`
- `data/strategy_grid_trades.csv`

## 專案結構

```
├── main.py                     # CLI 入口
├── scripts/
│   ├── run_pattern_match.py    # 型態相似度比對：樣板管理 / 回測 / 掃描
│   ├── run_sl_tp_backtest.py   # v1 止損/止盈 9 組合回測
│   └── run_strategy_grid.py    # v2 參數網格回測
├── src/
│   ├── backtest/               # 回測、前瞻追蹤
│   ├── data/                   # 股號清單、OHLCV、0050 基準
│   ├── indicators/             # 均線計算
│   ├── screener/               # 選股條件與掃描（均線回踩 + 題材動能）
│   ├── chart/                  # K 線圖
│   └── notify/                 # Telegram 推播
├── tests/                      # 單元測試
└── .github/workflows/          # 排程
```

## Telegram 推播說明

**預設（不加參數）：只推高檔收斂高勝率組合**
- 文字摘要：只列訊號日收盤離停損 ≥ 8% 的進場訊號（不含一般觀察名單、排除清單、族群共振）、1.5R 停利價、隔日提前停損價、法人籌碼
- 逐檔 K 線圖：`output/high_base/{股號}.png`
- 非交易日推一則「略過掃描」
- 以下各則只在 `--all-strategies` 時推播

**均線回踩 — 第一則**
- 本地預設：優化版 A+B 清單 + K 線圖
- **GitHub Actions / launchd**（`--grade-a-only`）：僅 A 級清單 + K 線圖

**前瞻回測 — 第二則（A 級批次）**
- 以掃描日往回推 **20 個交易日** 的信號日（例：6/29 → 6/1）之 A 級選股
- 停損 -10%/停利 +30% 批次勝率、均報酬與個股明細
- DB 無資料時自動以歷史掃描回補

**爆量價穩 — 第三則（每日預設）**
- 文字摘要（量能倍數、當日漲幅、產業族群）
- 逐檔 K 線圖：`output/volume_surge/{股號}.png`
- 測試關閉：`--skip-volume-surge`

**N漲W底假跌破 — 第四則（每日預設）**
- 文字摘要（前波漲幅、W 底兩腳價位、停利/停損價位、產業族群）
- 逐檔 K 線圖：`output/w_bottom/{股號}.png`
- 測試關閉：`--skip-w-bottom`

**漲停量縮整理 — 第五則（每日預設）**
- 文字摘要（漲停日/漲幅、day1→day4 量縮倍率、整理區間、停損/停利、產業族群）
- 逐檔 K 線圖：`output/limit_up_contraction/{股號}.png`
- 測試關閉：`--skip-limit-up`

**量增價平吃貨 → 放量突破（每日預設，觀察名單）**
- 文字摘要：🔥 今日突破（箱型、吃貨放量倍數、停損價、不追高價位、爆量警示、法人籌碼）與 👀 吃貨中（等待突破）
- 今日突破逐檔 K 線圖：`output/accumulation/{股號}.png`
- 測試關閉：`--skip-accumulation`

**型態相似度比對（`--all-strategies`，觀察名單）**
- 文字摘要：分數、最像的樣板、四項相似度、均線差距、距 60 日高、法人籌碼
- 逐檔對照圖（左：樣板窗口，右：命中股最近 60 根）：`output/pattern_match/{股號}.png`
- 測試關閉：`--skip-pattern`

**低位題材動能（選用，`--enable-theme`）**
- 文字摘要（熱門產業、市值/籌碼/漲幅）
- 逐檔 K 線圖：`output/theme/{股號}.png`

- 若無符合標的：各策略分別推送「今日無符合條件個股」
- 非交易日：推送「非交易日，略過掃描」

## 注意事項

- 全市場掃描約需 5～15 分鐘（視 FinMind / 網路速度）
- 強烈建議設定 `FINMIND_TOKEN`，yfinance 備援較慢且不穩
- **請勿將 `.env` 或 Token 提交至 Git**
- GitHub Actions 免費額度：私有 repo 每月 2,000 分鐘
- K 線圖會上傳至 GitHub Actions artifact（保留 7 天）
- 歷史回測首次執行約 15～30 分鐘，之後使用 24 小時快取