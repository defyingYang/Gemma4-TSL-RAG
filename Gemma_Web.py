import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig

# 1. 核心載入邏輯 (保持剛才成功的配置)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

MODEL_ID = "google/gemma-4-E4B-it"

print("正在初始化模型與網頁介面...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    low_cpu_mem_usage=True,
    max_memory={0: "4.5GiB", "cpu": "12GiB"}
)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

# 2. 定義翻譯函式
def translate_to_tsl(chinese_input):
    # 這裡放入你的 Few-shot 範例
    examples = [
        {"ch": "你別再長篇大論,請長話短說。", "tsl": "你 長舌 上下文 不 說 簡潔"},
        {"ch": "電視一直宣導要小心詐騙集團。", "tsl": "電視 以前 廣告 屢次 騙 注意 要"},
        {"ch": "他花了200元簽樂透。", "tsl": "他 樂透 買 200元"},
        {"ch": "意外很幸運的中了參獎。", "tsl": "忽然 及格 第三名 好幸運"},
        {"ch": "她這麼漂亮竟然嫁給這個醜男人,真是令人意外。", "tsl": "女 臉 美 嫁 他 醜 意料之外"}
    ]

    # 組裝 Prompt
    prompt = "<|turn>system\n你是一位台灣手語(TSL)翻譯專家。請參考範例將中文轉譯為精簡、具象的 TSL 標記。<turn|>\n"
    for ex in examples:
        prompt += f"<|turn>user\n中文：{ex['ch']}<turn|>\n<|turn>model\nTSL：{ex['tsl']}<turn|>\n"
    
    prompt += f"<|turn>user\n現在請翻譯：\n中文：{chinese_input}<turn|>\n<|turn>model\n"

    # 執行生成
    outputs = pipe(
        prompt,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
        stop_strings=["<turn|>"],
        tokenizer=tokenizer
    )
    
    # 處理輸出
    result = outputs[0]['generated_text'].split("model")[-1].replace("TSL：", "").strip()
    return result

# 3. 建立 Gradio 網頁介面
demo = gr.Interface(
    fn=translate_to_tsl,
    inputs=gr.Textbox(lines=2, placeholder="請輸入中文句子...", label="中文輸入"),
    outputs=gr.Textbox(label="TSL 手語標記翻譯"),
    title="畢業製作：TSL 台灣手語 AI 翻譯系統",
    description="基於 Google Gemma 4 模型的繁體中文轉台灣手語標記翻譯器。",
    examples=["警察最近一直在宣導過馬路要小心車子。", "今天天氣很好，我想出去玩。"]
)

if __name__ == "__main__":
    demo.launch(share=True) # share=True 會產生一個對外連結，可以傳給教授看