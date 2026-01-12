import os
import subprocess
import torch
import whisper

# 设置你的视频文件所在目录
VIDEO_DIR = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录"  # 可替换为你自己的路径

# 设置输出目录，避免和输入目录混淆
OUTPUT_DIR = r"G:\ShareVideo\vid_share\二创素材"

# 支持的视频扩展名
VIDEO_EXTS = [".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm"]

# 检测静音的最小间隔（秒）
SILENCE_GAP = 3
SEGMENT_INTERVAL = 60 # 每隔60秒检测一次语音间隔

# 检查是否支持 GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 加载 Whisper 本地模型（推荐 tiny, base, small, medium, large）
WHISPER_MODEL = whisper.load_model("large", device=DEVICE)


def get_video_duration(filepath):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of",
        "default=noprint_wrappers=1:nokey=1", filepath
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return float(result.stdout)


def get_segments_from_whisper(filepath):
    result = WHISPER_MODEL.transcribe(
        filepath,
        verbose=False,
        condition_on_previous_text=False,  # 避免前后依赖
        no_speech_threshold=0.6,           # 提高静音检测灵敏度
        word_timestamps=False
    )
    segments = result["segments"]
    cut_points = []
    last_cut = 0

    for seg in segments:
        start = seg['start']
        if start - last_cut >= SEGMENT_INTERVAL:
            cut_points.append(int(start))
            last_cut = start

    return cut_points


def split_by_timestamps(filepath, timestamps, output_dir):
    filename = os.path.splitext(os.path.basename(filepath))[0]
    os.makedirs(output_dir, exist_ok=True)

    duration = int(get_video_duration(filepath))
    all_cuts = timestamps + [duration]

    for i in range(len(all_cuts) - 1):
        start = all_cuts[i]
        end = all_cuts[i + 1]
        output_path = os.path.join(output_dir, f"{filename}_part{i + 1}.mp4")
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", str(start), "-i", filepath, "-t", str(end - start),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", output_path
        ]
        subprocess.run(command, check=True)

    print(f"✅ 成功切割：{filename}")


def batch_split_with_whisper(input_dir, output_dir):
    for fname in os.listdir(input_dir):
        if fname.startswith("._"):
            continue
        if any(fname.lower().endswith(ext) for ext in VIDEO_EXTS):
            full_path = os.path.join(input_dir, fname)
            filename = os.path.splitext(fname)[0]
            output_subdir = os.path.join(output_dir, filename)

            try:
                print(f"🔍 分析语音：{fname}")
                timestamps = get_segments_from_whisper(full_path)
                if timestamps:
                    split_by_timestamps(full_path, timestamps, output_subdir)
                else:
                    print(f"⚠️ 没有找到合适的切割点，跳过：{fname}")
            except Exception as e:
                print(f"❌ 处理失败：{fname}，错误：{e}")


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    batch_split_with_whisper(VIDEO_DIR, OUTPUT_DIR)
