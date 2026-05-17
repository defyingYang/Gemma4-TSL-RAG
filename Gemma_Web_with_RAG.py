import torch
import psycopg2
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from sentence_transformers import SentenceTransformer
import gc
from dotenv import load_model_vars, load_dotenv

# 加載環境變數
load_dotenv()

# 強制清理顯存，確保隨後加載安全
gc.collect()
torch.cuda.empty_cache()

# ================= 1. 系統初始化 (結合官方 Pipeline 與 4-bit 量化) =================
MODEL_ID = "google/gemma-4-E4B-it"
HF_TOKEN = os.getenv("HF_TOKEN")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

print(f"正在載入模型核心: {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
raw_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": 0}, # 強制全 GPU 運行，防止 Offload 報錯
    token=HF_TOKEN,
    low_cpu_mem_usage=True
)

# 依造官方說明書指導：使用 pipeline 封裝文本生成任務
print("正在建構官方規範 Text-Generation Pipeline...")
txt_pipe = pipeline(
    task="text-generation",
    model=raw_model,
    tokenizer=tokenizer
)

# 載入 Embedding 模型用於 RAG 檢索
embed_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# ================= 2. 核心功能函數 (雙軌檢索與 Prompt 增強) =================

def get_rag_context(query_text):
    """分別從兩表定額抽樣，確保必有教科書句型邏輯"""
    query_vector = embed_model.encode(query_text).tolist()
    conn = psycopg2.connect(dbname="tsl_rag_system", user="postgres", password=os.getenv("DB_PASSWORD"), host="localhost")
    cur = conn.cursor()
    
    # 教科書表抽 2 筆
    sql_knowledge = """
        SELECT chinese_sentence, tsl_markup AS tsl, logic_structure AS logic, 1 - (embedding <=> %s::vector) AS sim 
        FROM tsl_knowledge ORDER BY sim DESC LIMIT 2;
    """
    # 生活語料表抽 1 筆
    sql_general = """
        SELECT chinese_text AS chinese_sentence, tsl_text AS tsl, '一般生活對話' AS logic, 1 - (embedding <=> %s::vector) AS sim 
        FROM tsl_general_corpus ORDER BY sim DESC LIMIT 1;
    """
    
    cur.execute(sql_knowledge, (query_vector,))
    knowledge_rows = cur.fetchall()
    cur.execute(sql_general, (query_vector,))
    general_rows = cur.fetchall()
    
    cur.close()
    conn.close()
    return knowledge_rows + general_rows

def translate_tsl(chinese_input):
    """依照官方範本修改的標準對話流"""
    contexts = get_rag_context(chinese_input)
    
    # 1. System Instruction：給予最高階級的角色語法規範
    system_instruction = (
        "你是一位極度精確的台灣手語 (TSL) 翻譯官。\n"
        "在翻譯時，你必須強制遵守以下【台灣手語四大家族黃金語序公式】：\n"
        "1. 【時間與地點置前】：句中的時間（如：今天、晚上）或地點，必須挪到整句話的最開頭。手語不比中文的「是」！\n"
        "2. 【賓語前置（動詞後置）】：遇到「動詞 + 受詞/東西」（如：看電視），必須強制倒裝成「受詞 + 動詞」（如：電視 看）。\n"
        "3. 【主體嚴格置中】：主體標記（如：我、你、他、妹妹）絕對不能省略！請務必嚴格放在【時間之後】、且在【受詞之前】。\n"
        "4. 【意願助動詞後置】：表示心理意願的詞（如：想、喜歡、要），請放在主要動作的後方（如：看 想）。\n\n"
        "【標準手語語序總公式】：【時間 + 主體 + 受詞 + 動詞 + 意願】\n"
        "核心結構範例：「他今天晚上想看電視」 必須翻譯為 「今天 晚上 他 電視 看 想」\n\n"
        "請直接輸出目標句子的 TSL 標記字串（單字間以空白分隔），絕對不要包含任何解釋、中文、標點符號、控制標籤或多餘對話！"
    )
    
    # 2. User Content：塞入外部 RAG 知識庫與最終任務
    user_content = "### 參考教材規則與範例：\n\n"
    context_str = ""
    for i, (chn, tsl, logic, sim) in enumerate(contexts, 1):
        type_label = "教材句型" if logic != "一般生活對話" else "生活例句"
        ref_block = (
            f"範例 {i} [{type_label}] (相似度: {sim:.2f})：\n"
            f"- 中文原文：{chn}\n"
            f"- 語法邏輯：{logic}\n"
            f"- TSL 標記：{tsl}\n"
        )
        user_content += ref_block + "\n"
        context_str += ref_block + "\n"
    
    user_content += (
        f"### 翻譯任務\n"
        f"請遵循上述範例的語序風格，將此句轉換為 TSL 標記串：\n"
        f"- 中文目標：{chinese_input}\n"
        f"- TSL："
    )

    # 3. 建立標準 messages 陣列
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    # 為了在 Gradio 上展示「包含特殊 Token 的完整 Prompt」，我們手動呼叫 apply_chat_template 轉成字串顯示
    display_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # 4. 呼叫 Pipeline 進行推理 (會自動將陣列轉換為正確的特殊 Token 格式)
    outputs = txt_pipe(
        messages, 
        return_full_text=False,  # 關鍵：直接回傳新生成的文本，不需要手動切片
        max_new_tokens=32,       # 翻譯字串短，限制長度防止 AI 碎碎念
        temperature=0.1,         # 極低溫度，鎖死隨機性，逼迫它嚴格聽從範例
        top_p=0.9
    )
    
    # 清理答案中的殘留雜質
    tsl_result = outputs[0]['generated_text'].strip()
    tsl_result = tsl_result.replace("`", "").replace("\n", " ").strip()
    
    return tsl_result, display_prompt, context_str

# ================= 3. Gradio 介面佈局 =================

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤟 台灣手語 RAG 翻譯系統 (Gemma 4 官方範式優化版)")
    gr.Markdown("本系統採用 Gao 等人 (2023) 進階 RAG 架構優化，整合 `pipeline` 與對話模板控制。")
    
    with gr.Row():
        with gr.Column(scale=2):
            input_text = gr.Textbox(label="請輸入中文句子", placeholder="輸入：今天星期幾？", lines=2)
            btn = gr.Button("開始翻譯", variant="primary")
        
        with gr.Column(scale=3):
            output_tsl = gr.Textbox(label="✨ TSL 翻譯結果", interactive=False)

    with gr.Accordion("🔍 RAG 運作細節 (檢索與控制標籤)", open=False):
        with gr.Row():
            with gr.Column():
                output_context = gr.Textbox(label="1. 雙軌檢索資料 (教材句型+生活語料)", lines=10)
            with gr.Column():
                output_prompt = gr.Textbox(label="2. 底層送給 Gemma 4 的標準控制控制鏈 (Chat Template)", lines=10)

    btn.click(
        fn=translate_tsl, 
        inputs=input_text, 
        outputs=[output_tsl, output_prompt, output_context]
    )

if __name__ == "__main__":
    demo.launch(share=True)