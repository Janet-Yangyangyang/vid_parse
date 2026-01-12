"""
fast_whisper,需要GPU工具，大概3GB 有点重
main函数调用
 from utils.fast_whisper_segment import transcribe_and_segment
"""

from faster_whisper import WhisperModel
from typing import List, Tuple
import os
import torch

# 自动检测设备和最优精度
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    COMPUTE_TYPE = "int8_float32"  # 更兼容 than float16
else:
    COMPUTE_TYPE = "int8"
print(f"🚀 使用设备：{DEVICE}, 精度：{COMPUTE_TYPE}")

# 加载 faster-whisper 模型（可根据需要修改为 "base" / "large-v3"）
model = WhisperModel("medium", device=DEVICE, compute_type=COMPUTE_TYPE)

def transcribe_and_segment(audio_path: str, interval: int = 30) -> List[Tuple[int, int]]:
    """
    使用 faster-whisper 对音频/视频进行转录，并按时间间隔分段

    参数：
        audio_path (str): 输入音频或视频路径
        interval (int): 分段时间间隔（秒）

    返回：
        List[Tuple[int, int]]: 切割时间段 [(start, end), ...]
    """
    print(f"\n🧠 正在分析文件：{os.path.basename(audio_path)}")

    # 执行转录
    segments, info = model.transcribe(audio_path, language="zh", beam_size=5)

    # 收集所有语音片段的起止时间点
    timestamps = []
    for segment in segments:
        start = int(segment.start)
        end = int(segment.end)
        timestamps.append((start, end))

    # 使用间隔来切段（保守策略：只保留每 interval 秒为单位的分段点）
    cut_points = list(range(0, int(info.duration), interval))

    # 转为 (start, end) 段落对
    segment_pairs = []
    for i in range(len(cut_points) - 1):
        segment_pairs.append((cut_points[i], cut_points[i+1]))

    # 加入最后一个未覆盖段
    if cut_points[-1] < int(info.duration):
        segment_pairs.append((cut_points[-1], int(info.duration)))

    print(f"✂️ 共生成分段 {len(segment_pairs)} 段：{segment_pairs}")
    return segment_pairs
