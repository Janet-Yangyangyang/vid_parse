import whisper
import torch
import os
import subprocess
from typing import List, Tuple
import json
import hashlib


# 自动检测设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 使用设备：{DEVICE}")

# 默认加载 base 模型，可动态调整
DEFAULT_MODEL_SIZE = "base"
SMALL_MODEL_SIZE = "small"
MEDIUM_MODEL_SIZE = "medium"
LARGE_MODEL_SIZE = "large"  # 可改为 "large" 如需更高精度

# 使用缓存机制加载模型
_loaded_models = {}

def load_whisper_model(size: str):
    if size not in _loaded_models:
        _loaded_models[size] = whisper.load_model(size, device=DEVICE)
    return _loaded_models[size]

def detect_language(audio_path: str) -> str:
    """
    快速检测音频语言（使用 tiny 模型）
    """
    tiny_model = load_whisper_model("medium")
    result = tiny_model.transcribe(audio_path, task="transcribe", verbose=False)
    return result.get("language", "unknown")

def get_video_duration(filepath: str) -> float:
    try:
        result = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration", "-of",
            "default=noprint_wrappers=1:nokey=1", filepath
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        return float(result.stdout.decode("utf-8").strip())
    except Exception:
        try:
            import cv2
            cap = cv2.VideoCapture(filepath)
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            cap.release()
            if fps > 0:
                return float(frame_count / fps)
        except Exception:
            pass
        return 0.0

def convert_to_segments(cut_points: List[int], video_duration: int) -> List[Tuple[int, int]]:
    """
    将切割时间点转换为 (start, end) 区间段
    """
    if not cut_points:
        return []
    cut_points = sorted(cut_points)
    segments = []

    for i in range(len(cut_points) - 1):
        start = cut_points[i]
        end = cut_points[i + 1]
        if start != end:
            segments.append((start, end))

    # 补上最后一段
    if cut_points[-1] < video_duration:
        segments.append((cut_points[-1], int(video_duration)))

    return segments

def cut_video_segments(video_path: str, segments: List[Tuple[int, int]], output_dir: str):
    """
    使用 ffmpeg 按段切割视频，避免首帧花屏、无画面的问题。
    """
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(video_path))[0]

    for i, (start, end) in enumerate(segments):
        output_path = os.path.join(output_dir, f"{base_name}_part{i+1}.mp4")
        duration = end - start

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", video_path,
            "-t", str(duration),
            "-c:v", "libx264",  # 重新编码，确保兼容性
            "-preset", "ultrafast",  # 加速编码
            "-c:a", "aac",
            output_path
        ]

        print(f"🎬 正在导出分段 {i+1}: {start} - {end} => {output_path}")
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def transcribe_and_segment(audio_path: str, interval: int = 5) -> List[Tuple[int, int]]:
    """
    使用 Whisper 模型对视频或音频进行转录，并基于停顿生成时间段。
    支持转录结果缓存，加速多次运行。
    """
    print(f"\n🧠 正在分析文件：{os.path.basename(audio_path)}")

    # 👇 第一步：生成缓存文件路径（根据文件名哈希）
    file_hash = hashlib.md5(audio_path.encode('utf-8')).hexdigest()[:8]
    cache_path = os.path.join("outputs", "cache", f"whisper_{file_hash}.json")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    # 👇 第二步：检查缓存是否存在
    if os.path.exists(cache_path):
        print(f"🗂️ 发现缓存，正在加载：{cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            result = json.load(f)
    else:
        # 语言检测
        language = detect_language(audio_path)
        print(f"🌍 语言检测结果：{language}")

        # 模型选择
        if language in ["zh", "ja", "ko"]:
            model_size = "base"  # ⚠️ 用 base 代替 medium 提速
        else:
            model_size = DEFAULT_MODEL_SIZE

        model = load_whisper_model(model_size)

        # 👇 第三步：执行转录
        result = model.transcribe(
            audio_path,
            language=language,
            condition_on_previous_text=False,
            verbose=False,
            beam_size=1,
            best_of=1
        )

        # 👇 第四步：写入缓存
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"✅ 转录结果已缓存：{cache_path}")

    # 提取段落信息
    segments_raw = result.get("segments", [])

    # 基于语音间隔生成切割点
    cut_points = [0]
    last_cut = 0
    for seg in segments_raw:
        start = seg["start"]
        if start - last_cut >= interval:
            cut_points.append(int(start))
            last_cut = start

    print(f"✂️ 生成切割点：{cut_points}")

    # 获取视频时长
    video_duration = get_video_duration(audio_path)
    return convert_to_segments(cut_points, int(video_duration))

