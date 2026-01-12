from moviepy.editor import VideoFileClip
import os
import torch
import whisper
import csv
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import cv2
from pathlib import Path


# ==== 配置区域 ====
VIDEO_INPUT_DIR = r"E:\yangjinyu\test\input_videos"  # 上传视频的路径
OUTPUT_DIR = r"E:\yangjinyu\test\outputs"
INTERVAL = 3              # 每隔 interval 秒
DURATION = 2              # 每段持续 duration 秒
USE_SMART_PAUSE = False  # 是否启用语音停顿智能切割
WHISPER_MODEL_SIZE = "base"
BLIP_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==== 加载模型 ====
whisper_model = whisper.load_model(WHISPER_MODEL_SIZE).to(BLIP_DEVICE)

blip_local_path = Path("D:/PyProjects/vid_parse/models/blip-image-captioning-large").resolve()

if not blip_local_path.exists():
    raise FileNotFoundError(f"BLIP 模型路径不存在：{blip_local_path}")

blip_processor = BlipProcessor.from_pretrained(
    str(blip_local_path),  # 注意这里需要是字符串形式
    local_files_only=True
)
blip_model = BlipForConditionalGeneration.from_pretrained(blip_local_path, local_files_only=True).to(BLIP_DEVICE)

# 图像压缩 + 转换函数
def compress_and_transform_image(frame):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((320, 240))
    return image

def describe_frame(image: Image.Image):
    inputs = blip_processor(images=image, return_tensors="pt").to(BLIP_DEVICE)
    out = blip_model.generate(**inputs)
    caption = blip_processor.decode(out[0], skip_special_tokens=True)
    return caption

# 视频切割逻辑
def get_smart_cut_points(audio_path: str, total_duration: float, segment_length: float) -> list:
    result = whisper_model.transcribe(audio_path, language="en", fp16=torch.cuda.is_available())
    segments = result["segments"]
    cut_points = []
    last_end = 0.0
    for seg in segments:
        if seg["start"] - last_end >= segment_length:
            cut_points.append((last_end, last_end + segment_length))
            last_end = seg["start"]
    return cut_points

def get_interval_cut_points(duration_total: float, interval: int, segment_length: int):
    cut_points = []
    start = 0
    while start + segment_length <= duration_total:
        cut_points.append((start, start + segment_length))
        start += (interval + segment_length)
    return cut_points

def process_video(video_path: str):
    filename = os.path.splitext(os.path.basename(video_path))[0]
    video = VideoFileClip(video_path)
    audio_path = os.path.join(OUTPUT_DIR, f"{filename}_audio.wav")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    video.audio.write_audiofile(audio_path, logger=None)

    duration = video.duration
    # 获取切割点
    cut_points = get_smart_cut_points(audio_path, duration, DURATION) if USE_SMART_PAUSE else get_interval_cut_points(duration, INTERVAL, DURATION)

    # 语音识别全文
    full_transcript = whisper_model.transcribe(audio_path, language="en", fp16=torch.cuda.is_available())
    transcript_path = os.path.join(OUTPUT_DIR, f"{filename}_transcript.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(full_transcript["text"])

    # 处理每段视频
    csv_path = os.path.join(OUTPUT_DIR, f"{filename}_segments.csv")
    with open(csv_path, "w", newline='', encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Start", "End", "Frame_Description", "Speech_Text"])

        for start, end in cut_points:
            subclip = video.subclip(start, end)
            temp_frame_path = os.path.join(OUTPUT_DIR, f"{filename}_{int(start)}.jpg")

            # 获取封面帧并压缩
            frame = subclip.get_frame(0)
            image = compress_and_transform_image(frame)
            desc = describe_frame(image)

            # 获取语音片段
            temp_audio_path = os.path.join(OUTPUT_DIR, f"{filename}_{int(start)}.wav")
            subclip.audio.write_audiofile(temp_audio_path, logger=None)
            segment_text = whisper_model.transcribe(temp_audio_path, language="en", fp16=torch.cuda.is_available())["text"]

            # 写入csv
            writer.writerow([start, end, desc, segment_text])

            os.remove(temp_audio_path)

# 主函数：批量处理文件夹中的视频
def process_all_videos():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for file in os.listdir(VIDEO_INPUT_DIR):
        if file.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
            process_video(os.path.join(VIDEO_INPUT_DIR, file))

process_all_videos()
