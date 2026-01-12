"""
按照参考时长切割视频，切割时参考语音停顿，调整切割点位
输出：视频切片、切割点截图、视频整体语音解析、切割点图像描述
"""
import os
import csv
import cv2
import numpy as np
from datetime import datetime
from utils.audio_segment import transcribe_and_segment, cut_video_segments, detect_language
from utils.frame_extractor import extract_frames_at_timestamps
from utils.ocr_processor import OCRProcessor
from utils.image_caption import ImageCaptioner

# 图像预处理（提升OCR识别率）
def preprocess_image(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

# 单视频处理，结果累加到 all_results
def process_video(video_path: str, base_output_dir: str, all_results: list):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    frame_dir = os.path.join(base_output_dir, "frames", video_name)
    clip_dir = os.path.join(base_output_dir, "clips", video_name)
    os.makedirs(frame_dir, exist_ok=True)
    os.makedirs(clip_dir, exist_ok=True)

    print(f"\n🎬 正在处理视频：{video_name}")
    segments = transcribe_and_segment(video_path, interval=6)
    cut_video_segments(video_path, segments, clip_dir)
    print(f"🎯 分段时间：{segments}")

    frame_timestamps = [start for start, end in segments]
    extract_frames_at_timestamps(video_path, frame_timestamps, frame_dir)

    language = detect_language(video_path)
    ocr_processor = OCRProcessor()
    image_captioner = ImageCaptioner(model_dir="models/blip-image-captioning-large", translate=True)

    for i, (start, end) in enumerate(segments):
        print(f"🔍 分析帧 {i+1}: {start}-{end}")
        frame_path = os.path.join(frame_dir, f"{video_name}_{start}s.jpg")

        if not os.path.exists(frame_path):
            print(f"⚠️ 缺失帧图像：{frame_path}")
            continue

        image = cv2.imread(frame_path)
        if image is None:
            print(f"❌ 图像读取失败：{frame_path}")
            continue

        preprocessed = preprocess_image(image)
        ocr_text = ocr_processor.get_combined_text(preprocessed)
        caption = image_captioner.describe(frame_path)

        all_results.append({
            "video_name": video_name,
            "start_time": round(start, 2),
            "end_time": round(end, 2),
            "frame_path": frame_path,
            "ocr_text": ocr_text,
            "caption": caption
        })

# 主入口：批量视频统一导出 CSV
if __name__ == "__main__":
    INPUT_DIR = os.path.abspath(r"E:\yangjinyu\test\input_videos")
    OUTPUT_DIR = os.path.abspath(r"E:\yangjinyu\test\outputs")
    if not os.path.exists(INPUT_DIR):
        INPUT_DIR = os.path.join(os.getcwd(), "inputs")
        os.makedirs(INPUT_DIR, exist_ok=True)
    if not os.path.exists(OUTPUT_DIR):
        OUTPUT_DIR = os.path.join(os.getcwd(), "outputs")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    CSV_DIR = os.path.join(OUTPUT_DIR, "csv")
    os.makedirs(CSV_DIR, exist_ok=True)

    all_results = []

    for filename in os.listdir(INPUT_DIR):
        if filename.lower().endswith(('.mp4', '.mov', '.mkv', '.avi')):
            video_path = os.path.join(INPUT_DIR, filename)
            try:
                process_video(video_path, OUTPUT_DIR, all_results)
            except Exception as e:
                print(f"❌ 处理失败：{filename}，原因：{e}")

    # 统一写入 CSV
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    all_csv_path = os.path.join(CSV_DIR, f"all_video_segments_{timestamp}.csv")

    print("\n📝 写入总汇 CSV...")
    with open(all_csv_path, mode='w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["video_name", "start_time", "end_time", "frame_path", "ocr_text", "caption"])
        writer.writeheader()
        for row in all_results:
            writer.writerow(row)

    print(f"\n✅ 所有视频分析结果已写入：{all_csv_path}")
