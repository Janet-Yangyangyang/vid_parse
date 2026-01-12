import whisper
import torch
import os
from typing import List, Tuple

# 自动检测设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 使用设备：{DEVICE}")

# 默认加载 base 模型，可动态调整
DEFAULT_MODEL_SIZE = "base"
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
    tiny_model = load_whisper_model("tiny")
    result = tiny_model.transcribe(audio_path, task="transcribe", verbose=False)
    return result.get("language", "unknown")

def get_video_duration(filepath: str) -> float:
    import subprocess
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of",
        "default=noprint_wrappers=1:nokey=1", filepath
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return float(result.stdout)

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

def transcribe_and_segment(audio_path: str, interval: int = 30) -> List[Tuple[int, int]]:
    """
    自动选择模型、转录音频并生成时间段切割点

    参数：
        audio_path (str): 视频或音频路径
        interval (int): 切割间隔时间（单位：秒）

    返回：
        List[Tuple[int, int]]: 每段 (start, end) 时间对
    """
    print(f"\n🧠 正在分析文件：{os.path.basename(audio_path)}")

    # 步骤1：检测语言
    language = detect_language(audio_path)
    print(f"🌍 语言检测结果：{language}")

    # 步骤2：根据语言选择模型
    if language in ["zh", "ja", "ko"]:
        model_size = MEDIUM_MODEL_SIZE
    else:
        model_size = DEFAULT_MODEL_SIZE

    model = load_whisper_model(model_size)

    # 步骤3：转录音频
    result = model.transcribe(
        audio_path,
        language=language,
        condition_on_previous_text=False,
        verbose=False,
        beam_size=1,    # 默认是5，调成1会更快
        best_of=1       # 默认是5，调成1会更快
    )

    segments = result["segments"]

    # 步骤4：按间隔提取时间点
    cut_points = [0]
    last_cut = 0
    for seg in segments:
        start = seg['start']
        if start - last_cut >= interval:
            cut_points.append(int(start))
            last_cut = start

    print(f"✂️ 生成切割点：{cut_points}")

    # 步骤5：生成 (start, end) 段落结构
    video_duration = get_video_duration(audio_path)
    return convert_to_segments(cut_points, int(video_duration))
