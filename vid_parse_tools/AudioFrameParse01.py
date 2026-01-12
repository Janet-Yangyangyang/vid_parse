import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import imageio
imageio.plugins.ffmpeg.download = lambda: None
import os
import cv2
import base64
import tempfile
import shutil
import pandas as pd
import logging
from PIL import Image
from moviepy.editor import VideoFileClip
import torch
import whisper
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import MarianMTModel, MarianTokenizer
from pathlib import Path


# ==== 设置日志记录 ====
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==== 强制 Transformers 使用离线模式（若无本地模型请注释此行） ====
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from transformers.utils import logging as transformers_logging
transformers_logging.set_verbosity_error()

# ==== 检查是否有可用的 GPU ====
device = "cuda" if torch.cuda.is_available() else "cpu"
logging.info(f"使用设备：{device}")

# ==== 初始化本地 Whisper 模型（large） ====
whisper_model = whisper.load_model("large", device=device)  # 可选 tiny/base/small/medium/large
print(f"whisper使用设备：{whisper_model.device}")

# ==== 初始化本地 BLIP 图像描述模型（large） ====
# blip_local_path = os.path.join(os.path.dirname(__file__), "models", "blip-image-captioning-large")
# blip_processor = BlipProcessor.from_pretrained(blip_local_path, local_files_only=True)
# 推荐：用 Path 并 resolve，自动处理路径问题
blip_local_path = Path("D:/PyProjects/vid_parse/models/blip-image-captioning-large").resolve()

if not blip_local_path.exists():
    raise FileNotFoundError(f"BLIP 模型路径不存在：{blip_local_path}")

blip_processor = BlipProcessor.from_pretrained(
    str(blip_local_path),  # 注意这里需要是字符串形式
    local_files_only=True
)
blip_model = BlipForConditionalGeneration.from_pretrained(blip_local_path, local_files_only=True).to(device)


# ==== 初始化英文转中文翻译模型（本地） ====
translation_model_path = Path(r"D:\PyProjects\vid_parse\models\opus-mt-en-zh")
translation_model_path = translation_model_path.resolve()

if not translation_model_path.exists():
    raise FileNotFoundError(f"本地翻译模型路径不存在：{translation_model_path}")

translator_tokenizer = MarianTokenizer.from_pretrained(str(translation_model_path), local_files_only=True)
translator_model = MarianMTModel.from_pretrained(str(translation_model_path), local_files_only=True).to(device)


def translate_to_chinese(text):
    inputs = translator_tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)
    translated = translator_model.generate(**inputs)
    return translator_tokenizer.decode(translated[0], skip_special_tokens=True)

# ==== 使用本地 Whisper 进行语音转录 ====
def transcribe_audio_local(video_path):
    audio_path = tempfile.mktemp(suffix=".mp3")
    os.system(f"ffmpeg -y -i \"{video_path}\" -vn -ar 16000 -ac 1 -f mp3 \"{audio_path}\"")
    result = whisper_model.transcribe(audio_path)
    os.remove(audio_path)
    return result["text"]

# ==== 视频截图函数 ====
def extract_frames(video_path, output_dir, max_frames):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration_sec = total_frames / fps if fps else 0

    interval = duration_sec / max_frames if max_frames else 1
    timestamps = [int(i * interval * fps) for i in range(max_frames)]

    saved_paths = []
    for i, frame_no in enumerate(timestamps):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if ret:
            img_path = os.path.join(output_dir, f"frame_{i}.jpg")
            cv2.imwrite(img_path, frame)
            saved_paths.append(img_path)
    cap.release()
    return saved_paths, duration_sec

# ==== 使用本地 BLIP 分析图片内容并翻译为中文 ====
def describe_images_with_blip(image_paths):
    descriptions = []
    for i, path in enumerate(image_paths):
        try:
            raw_image = Image.open(path).convert('RGB')
            inputs = blip_processor(raw_image, return_tensors="pt").to(device)
            out = blip_model.generate(**inputs)
            caption_en = blip_processor.decode(out[0], skip_special_tokens=True)
            caption_zh = translate_to_chinese(caption_en)
            descriptions.append(f"图{i+1}: {caption_zh}（{caption_en}）")
        except Exception as e:
            logging.error(f"图像分析失败：{path}, 错误：{e}")
    return "\n".join(descriptions)

# ==== 视频批量处理入口 ====
def analyze_videos(video_folder, output_csv):
    results = []
    temp_dir = tempfile.mkdtemp()

    for fname in os.listdir(video_folder):
        if not fname.lower().endswith((".mp4", ".webm")):
            continue

        full_path = os.path.join(video_folder, fname)
        logging.info(f"处理视频：{fname}")

        # 语音转录（使用本地 Whisper）
        try:
            speech_text = transcribe_audio_local(full_path)
        except Exception as e:
            logging.error(f"音频转录失败：{e}")
            speech_text = "语音转写失败"

        # 获取截图数量依据
        clip = VideoFileClip(full_path)
        duration = clip.duration  # 秒
        if duration <= 600:
            max_frames = 10
        elif duration <= 1800:
            max_frames = 10
        else:
            max_frames = 15

        # 视频截图
        img_dir = os.path.join(temp_dir, os.path.splitext(fname)[0])
        os.makedirs(img_dir, exist_ok=True)
        img_paths, _ = extract_frames(full_path, img_dir, max_frames)

        # 场景分析（使用 BLIP）
        try:
            visual_text = describe_images_with_blip(img_paths)
        except Exception as e:
            logging.error(f"视觉摘要失败：{e}")
            visual_text = "图像分析失败"

        # 汇总信息
        results.append({
            "file_name": fname,
            "duration": f"{int(duration // 60)}:{int(duration % 60):02d}",
            "speech_summary": speech_text.strip(),
            "visual_summary": visual_text.strip()
        })

    # 输出为 CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    shutil.rmtree(temp_dir)
    logging.info(f"✅ 所有视频处理完成，结果已保存至 {output_csv}")

# ==== 使用示例 ====
if __name__ == "__main__":
    analyze_videos(r"E:\yangjinyu\test\input_videos", r"E:\yangjinyu\test\outputs\video_report.csv")


# r"E:\yangjinyu\dl_temp_save\地球村特色菜\KoreaHealingboy\converted_mp4_high_quality"
# r"E:\yangjinyu\dl_temp_save\地球村特色菜\KoreaHealingboy"
# r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录"
# r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\video_report.csv"

