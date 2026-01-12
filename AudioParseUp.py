import os
import subprocess
import torch
import whisper
import csv
import json
from datetime import datetime
from opencc import OpenCC


# 配置
USE_OPENCC = True
WHISPER_MODEL_SIZE = "small"
# INPUT_DIR = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\美国"
# OUTPUT_DIR = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\美国\parse_text"
# INPUT_DIR = r"E:\yangjinyu\dl_temp_save\动物离谱说\input_videos"  # 批量处理目录
# OUTPUT_DIR = r"E:\yangjinyu\dl_temp_save\动物离谱说\parse_text"
INPUT_DIR = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\v2parse"  # 批量处理目录
OUTPUT_DIR = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\v2parse"
AUDIO_TEMP_DIR = "vid_parse_tools/temp_audio"

def extract_audio_from_video(video_path: str, output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    command = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1",
        output_path
    ]
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path

def convert_chinese(text: str, opencc_converter) -> str:
    return opencc_converter.convert(text)

def save_transcription_results(base_filename: str, result: dict):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.basename(base_filename)
    base_name_no_ext = os.path.splitext(base_name)[0]

    txt_path = os.path.join(OUTPUT_DIR, f"{base_name_no_ext}_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(result["text"])

    json_path = os.path.join(OUTPUT_DIR, f"{base_name_no_ext}_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    csv_path = os.path.join(OUTPUT_DIR, f"{base_name_no_ext}_{timestamp}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "text"])
        for seg in result["segments"]:
            writer.writerow([seg["start"], seg["end"], seg["text"]])

    print(f"✅ 已保存：\n- TXT: {txt_path}\n- JSON: {json_path}\n- CSV: {csv_path}")

def transcribe_file(file_path: str, model, opencc_converter):
    ext = os.path.splitext(file_path)[1].lower()
    is_video = ext in [".mp4", ".mov", ".avi", ".mkv", ".webm"]
    audio_path = os.path.join(AUDIO_TEMP_DIR, os.path.basename(file_path) + ".wav") if is_video else file_path
    if is_video:
        print(f"🎞️ 从视频提取音频：{file_path}")
        extract_audio_from_video(file_path, audio_path)

    print(f"🔍 识别：{file_path}")
    result = model.transcribe(audio_path, language=None, verbose=False)

    if USE_OPENCC:
        # 只对中文文本繁简转换
        if 'language' in result and result['language'].startswith('zh'):
            print("🔄 进行繁简转换")
            result["text"] = convert_chinese(result["text"], opencc_converter)
            for seg in result["segments"]:
                seg["text"] = convert_chinese(seg["text"], opencc_converter)

    save_transcription_results(file_path, result)

    if is_video and os.path.exists(audio_path):
        os.remove(audio_path)

def batch_process(input_dir: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(AUDIO_TEMP_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(WHISPER_MODEL_SIZE, device=device)
    opencc_converter = OpenCC('t2s')

    files = [f for f in os.listdir(input_dir) if f.lower().endswith(
        ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.mp3', '.wav', '.m4a')
    )]

    for file in files:
        try:
            full_path = os.path.join(input_dir, file)
            transcribe_file(full_path, model, opencc_converter)
        except Exception as e:
            print(f"[ERROR] 处理失败 {file}: {e}")

if __name__ == "__main__":
    batch_process(INPUT_DIR)
