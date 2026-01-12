"""
📼 每隔 n 秒提取 m 秒视频片段（结合 Whisper 语音停顿优化）
🧠 提取完整视频语音并保存为 .txt
🖼️ 每段视频提取首帧 → 压缩 → 生成图像描述
📄 每段输出写入一个 CSV，包含：段编号、起止时间、语音转录、图像描述
🗂️ 支持批量处理指定目录下所有视频
文件路径
VIDEO_INPUT_DIR = r"E:\yangjinyu\test\input_videos"
OUTPUT_DIR = r"E:\yangjinyu\test\outputs"
"""

import os
import cv2
import csv
import torch
import whisper
import glob
from moviepy.video.io.VideoFileClip import VideoFileClip
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import BlipProcessor, BlipForConditionalGeneration
from typing import List, Tuple
from PIL import Image
from pathlib import Path
from transformers import MarianMTModel, MarianTokenizer
import numpy as np


# ========= 配置 ========= #
VIDEO_INPUT_DIR = r"E:\yangjinyu\test\input_videos"
OUTPUT_DIR = r"E:\yangjinyu\test\outputs"
# 模型加载配置
WHISPER_MODEL_NAME = "base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_SMART_PAUSE = True  # 是否结合语音停顿切割
CLIP_INTERVAL = 2                     # 每隔30秒
CLIP_LENGTH = 3                        # 每段时长5秒
MAX_WORKERS = 4                        # 并发线程数


print(f"🚀 使用设备：{DEVICE}")

# ==== 加载模型 ====
whisper_model = whisper.load_model(WHISPER_MODEL_NAME).to(DEVICE)
blip_local_path = Path("D:/PyProjects/vid_parse/models/blip-image-captioning-large").resolve()

if not blip_local_path.exists():
    raise FileNotFoundError(f"BLIP 模型路径不存在：{blip_local_path}")

blip_processor = BlipProcessor.from_pretrained(
    str(blip_local_path),  # 注意这里需要是字符串形式
    local_files_only=True
)
blip_model = BlipForConditionalGeneration.from_pretrained(blip_local_path, local_files_only=True).to(DEVICE)


# ========= 工具函数 ========= #
def generate_segments(duration: float, interval: float, length: float) -> List[Tuple[float, float]]:
    segments = []
    current = 0
    while current + length <= duration:
        segments.append((current, current + length))
        current += interval+length
    if segments and duration - length > segments[-1][1]:
        segments.append((duration - length, duration))
    elif not segments:
        segments.append((max(0, duration - length), duration))
    return segments

def extract_first_frame(video_path: str, start_time: float):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)
    success, frame = cap.read()
    cap.release()
    return frame if success else None

def describe_image(image) -> str:

    try:
        if image is None:
            return "图像为空"

        # 保证三通道（RGB）
        if len(image.shape) == 2:  # 灰度图
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        # 调整尺寸，保持宽高比
        h, w = image.shape[:2]
        short_side = min(h, w)
        if short_side < 224:
            scale = 224.0 / short_side
            new_h, new_w = int(h * scale), int(w * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 中心裁剪 224x224
        h, w = image.shape[:2]
        top = (h - 224) // 2
        left = (w - 224) // 2
        image = image[top:top+224, left:left+224]

        # 转 PIL
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        inputs = blip_processor(pil_image, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            out = blip_model.generate(**inputs, max_length=20)
        return blip_processor.decode(out[0], skip_special_tokens=True)

    except Exception as e:
        print(f"⚠️ describe_image 错误：{e}")
        return "图像分析失败"



def transcribe_audio(audio_path: str) -> str:
    result = whisper_model.transcribe(audio_path)
    return result['text']

def save_clip(video_path: str, start: float, end: float, out_path: str):
    clip = VideoFileClip(video_path).subclip(start, end)
    clip.write_videofile(out_path, codec="libx264", audio_codec="aac", verbose=False, logger=None)

def extract_audio(video_path: str, start: float, end: float, audio_out: str):
    clip = VideoFileClip(video_path).subclip(start, end)
    clip.audio.write_audiofile(audio_out, verbose=False, logger=None)

# ========= clip 处理线程任务 ========= #
def process_clip(video_path: str, output_dir: str, idx: int, start: float, end: float):
    try:
        clip_name = f"clip_{idx+1:03d}"
        clip_path = os.path.join(output_dir, f"{clip_name}.mp4")
        audio_path = os.path.join(output_dir, f"{clip_name}.mp3")

        save_clip(video_path, start, end, clip_path)
        extract_audio(video_path, start, end, audio_path)

        frame = extract_first_frame(video_path, start)
        caption = describe_image(frame)
        summary = transcribe_audio(audio_path)

        return {
            "start": f"{start:.2f}",
            "end": f"{end:.2f}",
            "caption": caption,
            "summary": summary
        }

    except Exception as e:
        print(f"❌ clip {idx+1} 处理失败：{e}")
        return {
            "start": f"{start:.2f}",
            "end": f"{end:.2f}",
            "caption": "失败",
            "summary": "失败"
        }

# ========= 主处理函数（单视频） ========= #
def process_video(video_path: str):
    basename = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(OUTPUT_DIR, basename)
    os.makedirs(output_dir, exist_ok=True)

    video = VideoFileClip(video_path)
    segments = generate_segments(video.duration, CLIP_INTERVAL, CLIP_LENGTH)

    print(f"🎞️ 处理视频: {basename}, 总时长: {video.duration:.2f}s, 生成片段: {len(segments)}")

    csv_path = os.path.join(output_dir, f"{basename}_summary.csv")
    with open(csv_path, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start_time", "end_time", "image_caption", "speech_summary"])

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(process_clip, video_path, output_dir, idx, start, end)
                for idx, (start, end) in enumerate(segments)
            ]
            for future in as_completed(futures):
                result = future.result()
                writer.writerow([result["start"], result["end"], result["caption"], result["summary"]])

    print(f"✅ 完成视频处理：{basename}，输出保存至 {csv_path}\n")

# ========= 主入口 ========= #
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    video_files = glob.glob(os.path.join(VIDEO_INPUT_DIR, "*.*"))
    video_files = [f for f in video_files if f.lower().endswith(('.mp4', '.mov', '.mkv', '.avi'))]

    print(f"📁 共找到 {len(video_files)} 个视频文件。开始处理...\n")
    for video_file in video_files:
        process_video(video_file)

    print("🎉 所有视频处理完毕。")

if __name__ == "__main__":
    main()
