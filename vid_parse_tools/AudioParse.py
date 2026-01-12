"""
只翻译英文、增加全文输出、所有的字幕输出到一个csv，比较方便上传到多维表格，增加GPU清理、
模型名称	    参数量	大小	    推理速度	    识别准确率	        适合设备/用途
tiny	    39M	    ~75MB	非常快	    较低	低端设备，        快速测试
base	    74M	    ~140MB	快	        一般	中等任务，        快速处理
small	    244M	~460MB	较快	        较好	                精度和速度平衡
medium	    769M	~1.5GB	中等	        高	                推荐通用使用
large	    1550M	~3GB	慢	        非常高	            高精度需求，如字幕制作
large-v2	1550M	~3GB	同 large	更好	                精度更高的升级版（推荐）
"""


import os
import torch
import csv
from datetime import datetime
from transformers import MarianMTModel, MarianTokenizer
import whisper


# ========= 全局配置 ========= #
# VIDEO_INPUT_DIR = r"E:\yangjinyu\dl_temp_save\动物离谱说"
# OUTPUT_DIR = r"E:\yangjinyu\dl_temp_save\动物离谱说\parse_text"
# VIDEO_INPUT_DIR = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\美国E:\yangjinyu\test\input_videos"
# OUTPUT_DIR = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\美国\parse_text"
VIDEO_INPUT_DIR = r"E:\yangjinyu\test\input_videos"
OUTPUT_DIR = r"E:\yangjinyu\test\outputs"
TRANSLATION_MODEL_DIR = r"D:\PyProjects\vid_parse\models\opus-mt-en-zh"  # 英文->中文模型路径
model_name = "medium"
cache_dir = os.path.expanduser("~/.cache/whisper")
model_path = os.path.join(cache_dir, f"{model_name}.pt")


# ========= 初始化设备 ========= #
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {device}")

# ========= 初始化 Whisper 模型 ========= #
try:
    whisper_model = whisper.load_model(model_name, device=device)
except RuntimeError as e:
    if "checksum does not match" in str(e).lower():
        print(f"[⚠️ 警告] 模型文件损坏（{model_name}），正在删除并重新下载...")
        if os.path.exists(model_path):
            os.remove(model_path)
        whisper_model = whisper.load_model(model_name, device=device)
    else:
        raise e

# ========= 初始化英文->中文翻译模型 ========= #
translator_tokenizer = MarianTokenizer.from_pretrained(TRANSLATION_MODEL_DIR, local_files_only=True)
translator_model = MarianMTModel.from_pretrained(TRANSLATION_MODEL_DIR, local_files_only=True).to(device)

def translate_to_zh(text):
    inputs = translator_tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)
    translated = translator_model.generate(**inputs)
    return translator_tokenizer.batch_decode(translated, skip_special_tokens=True)[0]

def transcribe_and_translate(video_path):
    result = whisper_model.transcribe(video_path, task="transcribe", language=None)
    detected_language = result.get("language", "")
    print(f"[INFO] Detected language: {detected_language}")

    segments = result["segments"]
    results = []

    full_original = []
    full_translated = []

    is_english = detected_language.lower() == "en"

    for segment in segments:
        start = segment["start"]
        end = segment["end"]
        text = segment["text"].strip()

        if is_english:
            try:
                translated = translate_to_zh(text)
            except Exception as e:
                print(f"[WARN] 翻译失败: {e}")
                translated = ""
        else:
            translated = ""

        results.append({
            "start": start,
            "end": end,
            "original": text,
            "translated": translated
        })

        full_original.append(text)
        if is_english:
            full_translated.append(translated)

    return results, " ".join(full_original), " ".join(full_translated) if is_english else ""

def save_segment_csv(all_results, output_csv_path):
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    with open(output_csv_path, mode='w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=["video", "start", "end", "original", "translated"])
        writer.writeheader()
        for video, results in all_results.items():
            for row in results:
                writer.writerow({"video": video, **row})

def append_full_text_csv(full_text_path, full_text_rows):
    file_exists = os.path.exists(full_text_path)
    with open(full_text_path, mode='a', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=["video", "full_original_text", "full_translated_text"])
        if not file_exists:
            writer.writeheader()
        for row in full_text_rows:
            writer.writerow(row)

def process_all_videos():
    all_results = {}
    full_text_rows = []

    for filename in os.listdir(VIDEO_INPUT_DIR):
        if filename.lower().endswith(('.mp4', '.mov', '.mkv', '.webm')):
            video_path = os.path.join(VIDEO_INPUT_DIR, filename)
            print(f"[INFO] Processing {filename}...")
            try:
                segments, full_orig, full_trans = transcribe_and_translate(video_path)
                all_results[filename] = segments
                full_text_rows.append({
                    "video": filename,
                    "full_original_text": full_orig,
                    "full_translated_text": full_trans
                })
            except Exception as e:
                print(f"[ERROR] Failed to process {filename}: {e}")

    # 保存带时间的逐句字幕
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    segment_csv_path = os.path.join(OUTPUT_DIR, f"transcription_results_{timestamp}.csv")
    save_segment_csv(all_results, segment_csv_path)
    print(f"[INFO] 分段字幕 CSV 保存至: {segment_csv_path}")

    # 追加写入完整转录文本 CSV
    full_text_csv_path = os.path.join(OUTPUT_DIR, "trans_full_text.csv")
    append_full_text_csv(full_text_csv_path, full_text_rows)
    print(f"[INFO] 完整文本 CSV 写入/更新至: {full_text_csv_path}")

if __name__ == "__main__":
    process_all_videos()
