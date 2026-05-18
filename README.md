# Gemma4-TSL-RAG: 台灣手語 RAG 智慧翻譯系統 (Taiwanese Sign Language Translation System)

本專案是一個基於 **進階檢索增強生成 (Advanced RAG)** 架構的繁體中文至**台灣手語 (TSL, Taiwanese Sign Language)** 標記串翻譯系統。核心採用最新開源的 **Google Gemma-4-E4B-it** 大型語言模型，並針對消費級顯卡（如 RTX 4050 6GB）進行了 **4-bit 權重量化 (BitsAndBytes)** 部署。

為了解決傳統 LLM 易受漢語語序干擾（漢化手語）的痛點，本系統創新地結合了**動態語料檢索**與**靜態手語黃金語序專家系統（Rule-based Guardrails）**，實現高度道地、符合空間文法的台灣手語翻譯。

This project implements an **Advanced Retrieval-Augmented Generation (RAG)** pipeline to translate Traditional Chinese into **Taiwanese Sign Language (TSL)** glosses. Powered by **Google Gemma-4-E4B-it** with **4-bit quantization (BitsAndBytes)**, it resolves standard LLM word-order alignment errors by pairing semantic database routing with rule-based grammatical guardrails.

---

##  核心技術 (Key Features)

* **進階雙軌定額檢索 (Advanced Hybrid Retrieval)**：
  個別從教材與生活語料中「定額抽樣」，系統會從教育部台灣手語教材（第 9-18 冊）中強制抽樣 2 筆具備 `logic_structure`（語法邏輯）的句型模板，再結合 1 筆通用生活對話語料，提供 LLM 最具結構性的 Context 增強，防止文法規則被高相似度的日常對話雜訊擠掉。
  
* **結構錨定護欄 (Structural Anchoring Guardrails)**：
  於 `System Prompt` 中實作台灣手語四大黃金文法守則（時間置前、賓語前置、主體嚴格置中、意願動詞後置），建立毫無歧義的總公式鏈（`【時間 + 主體 + 受詞 + 動詞 + 意願】`），強迫大模型在推理時進行精準的特徵對齊。
  
* **官方對話範式優化 (Chat Template Integration)**：
  完全遵循 Gemma 4 官方指令微調規範，導入 `apply_chat_template` 抽象層與 `pipeline` 架構。透過 `<|turn>system`、`<|turn>user` 的嚴格隔離，將創造力溫度鎖死在穩定推論範疇 ($temperature = 0.1$)，大幅抑制模型幻覺（Hallucination）。
  
* **輕量化在地部署 (Edge-AI Optimization)**：
  利用 `transformers` 與 `bitsandbytes` 技術，將 40 億參數模型壓縮至約 2.5GB 顯存佔用。搭配 `pgvector` 向量資料庫（PostgreSQL）與 `SentenceTransformer` 進行即時語意比對，並以 `Gradio` 建構直覺、透明的 RAG 運作細節展示介面。

---

##  系統架構 (System Architecture)

1. **使用者輸入 (User Input)**：輸入繁體中文句子（例如：「我今天晚上想看電視」）。
2. **Embedding 向量化**：使用 `paraphrase-multilingual-MiniLM-L12-v2` 將文本轉為 384 維度向量。
3. **pgvector 檢索**：至 PostgreSQL 跨表比對相似度，取出 2 筆教材句型與 1 筆生活例句。
4. **Prompt 注入**：將黃金語序守則（System）與檢索結果（User）包裝進 Gemma 4 官方對話模板。
5. **LLM 推理**：由量化後的 Gemma-4-E4B-it 於本機 GPU 完成翻譯。
6. **介面呈現**：Gradio 即時輸出 TSL 標記串並動態展示 RAG 檢索細節。

---

##  專案結構 (Repository Structure)

```text
├── 句型整理/             # 原始台灣手語教材 JSON 數據集 (B9.json ~ B12.json)
├── Gemma_Web_with_RAG.py # Gradio 核心 Web 介面與 RAG 翻譯主程式
├── .gitignore            # Git 忽略清單 (已安全排除 .env 與 venv)
├── .env.example          # 環境變數空白範本
├── requirements.txt      # 專案依賴套件清單
└── README.md             # 本說明文件
```

---

##  繁體中文技術手冊 (PostgreSQL & pgvector Guide)

### 1. 資料庫初始化與 Schema

在您的 PostgreSQL 實例中啟用向量擴充功能（每個資料庫只需執行一次）：

```tsql
CREATE EXTENSION IF NOT EXISTS vector;
```

建立雙軌知識庫資料表，配置 384 維度的向量欄位：

```sql
-- 1. 教材句型知識庫 (教育部 9-18 冊台灣手語教材)
CREATE TABLE tsl_knowledge (
    id bigserial PRIMARY KEY,
    book_name varchar(50),
    unit_name varchar(100),
    pattern_no integer,
    description text,
    logic_structure text,      -- 紀錄手語語法邏輯結構 (例：時間 + 做某事1 + 要)
    chinese_sentence text,
    tsl_markup text,
    embedding vector(384)       -- 384 維度特徵向量
);

-- 2. 通用語料庫 (日常對話生活語料)
CREATE TABLE tsl_general_corpus (
    id bigserial PRIMARY KEY,
    chinese_text text,
    tsl_text text,
    embedding vector(384)       -- 384 維度特徵向量
);
```

### 2. 雙軌定額檢索範例

#### A. 抽取語法結構軌道 (教材知識庫 - 限制 2 筆)
```sql
SELECT chinese_sentence, tsl_markup AS tsl, logic_structure AS logic, 1 - (embedding <=> %s::vector) AS sim 
FROM tsl_knowledge 
ORDER BY sim DESC LIMIT 2;
```

#### B. 抽取詞彙上下文軌道 (通用語料庫 - 限制 1 筆)
```sql
SELECT chinese_text AS chinese_sentence, tsl_text AS tsl, '一般生活對話' AS logic, 1 - (embedding <=> %s::vector) AS sim 
FROM tsl_general_corpus 
ORDER BY sim DESC LIMIT 1;
```

### 3. HNSW 大規模索引擴展
當語料矩陣規模擴展至十萬筆以上時，建立 HNSW（分層導航小 worldview）索引以加速餘弦距離比對：

```sql
CREATE INDEX ON tsl_knowledge USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX ON tsl_general_corpus USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
```

在連線階段動態擴大圖搜尋的候選池以調優召回率：
```sql
SET hnsw.ef_search = 100;
```

---

## 🇬🇧 English Technical Manual (PostgreSQL & pgvector Guide)

### 1. Database Initialization & Schema

Enable the vector extension in your PostgreSQL instance (do this once per database):

```tsql
CREATE EXTENSION IF NOT EXISTS vector;
```

Create the dual-track knowledge-base tables with a 384-dimensional vector column:

```sql
-- 1. Textbook Grammar Knowledge Base (TSL Textbooks Vol. 9-18)
CREATE TABLE tsl_knowledge (
    id bigserial PRIMARY KEY,
    book_name varchar(50),
    unit_name varchar(100),
    pattern_no integer,
    description text,
    logic_structure text,      -- Captures structural grammar laws (e.g., Time + Action + Intention)
    chinese_sentence text,
    tsl_markup text,
    embedding vector(384)       -- 384 Dimensions
);

-- 2. General Conversation Corpus
CREATE TABLE tsl_general_corpus (
    id bigserial PRIMARY KEY,
    chinese_text text,
    tsl_text text,
    embedding vector(384)       -- 384 Dimensions
);
```

### 2. Dual-Track Fixed-Proportion Retrieval

#### A. Extracting Syntactic Structures (Textbook Track - LIMIT 2)
```sql
SELECT chinese_sentence, tsl_markup AS tsl, logic_structure AS logic, 1 - (embedding <=> %s::vector) AS sim 
FROM tsl_knowledge 
ORDER BY sim DESC LIMIT 2;
```

#### B. Extracting Lexical Context (Corpus Track - LIMIT 1)
```sql
SELECT chinese_text AS chinese_sentence, tsl_text AS tsl, '一般生活對話' AS logic, 1 - (embedding <=> %s::vector) AS sim 
FROM tsl_general_corpus 
ORDER BY sim DESC LIMIT 1;
```

### 3. HNSW Indexing for Scalability
When the training matrix scales beyond 10^5 rows, implement an HNSW index to construct an approximate nearest neighbor multilayer graph optimized for Cosine Distance:

```sql
CREATE INDEX ON tsl_knowledge USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX ON tsl_general_corpus USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
```

Dynamically scale the candidate pool size per batch session to preserve optimal recall depth:
```sql
SET hnsw.ef_search = 100;
```

---

##  環境安裝與配置 (Installation & Setup)

### 1. 複製專案與環境準備
```bash
git clone https://github.com/defyingYang/Gemma4-TSL-RAG.git
cd Gemma4-TSL-RAG

# 建立並啟用虛擬環境
python -m venv venv_tsl
# Windows 啟用指令：
.\venv_tsl\Scripts\activate
```

### 2. 安裝套件
```bash
pip install -r requirements.txt
```

### 3. 設定環境變數 (.env)
請將專案根目錄下的 `.env.example` 複製並重命名為 `.env`，並填入你的安全金鑰：
```text
HF_TOKEN=你的_HuggingFace_Token
DB_PASSWORD=你的_PostgreSQL_密碼
```

---

##  快速啟動 (Usage)

確保本機 PostgreSQL 服務已啟動，且資料庫中已匯入教材與語料數據後，執行主程式：

```bash
python Gemma_Web_with_RAG.py
```
啟動後，終端機會產生一個 Gradio 的本機網址（例如 `http://127.0.0.1:7860`），在瀏覽器打開即可開始進行台灣手語 RAG 翻譯測試！
```