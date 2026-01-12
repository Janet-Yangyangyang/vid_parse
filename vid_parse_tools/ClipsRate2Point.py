import os
import subprocess

VIDEO_EXTS = ['.mp4', '.mov', '.mkv', '.avi']  # 可按需扩展


def get_video_duration(filepath):
    """获取视频时长（秒）"""
    result = subprocess.run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        filepath
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    try:
        return float(result.stdout.strip())
    except:
        print(f"⚠️ 无法获取时长: {filepath}")
        return None


def extract_segment_by_fraction(filepath, output_dir, start_frac=1 / 3, end_frac=2 / 3):
    """根据起止比例截取视频片段"""
    filename = os.path.basename(filepath)
    name, ext = os.path.splitext(filename)

    duration = get_video_duration(filepath)
    if duration is None:
        return

    if not (0 < start_frac < end_frac < 1):
        print(f"❌ 无效的截取比例：start_frac={start_frac}, end_frac={end_frac}")
        return

    start_time = duration * start_frac
    end_time = duration * end_frac
    segment_duration = end_time - start_time

    output_path = os.path.join(output_dir, f"{name}_segment{ext}")

    cmd = [
        "ffmpeg",
        "-hwaccel", "cuda",
        "-ss", str(start_time),
        "-i", filepath,
        "-t", str(segment_duration),
        "-c:v", "h264_nvenc",
        "-preset", "fast",
        "-cq", "23",
        "-vf", "format=yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-y",  # 覆盖输出
        output_path
    ]

    print(f"🎬 正在处理: {filename} （{start_frac:.2f}~{end_frac:.2f}）")
    subprocess.run(cmd)


def batch_extract_segments(input_dir, output_dir, start_frac=1 / 3, end_frac=2 / 3):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.startswith("._"):
            continue
        if any(fname.lower().endswith(ext) for ext in VIDEO_EXTS):
            full_path = os.path.join(input_dir, fname)
            extract_segment_by_fraction(full_path, output_dir, start_frac, end_frac)


if __name__ == "__main__":
    # 🔧 配置路径和截取比例
    INPUT_DIR = r"E:\yangjinyu\test\input_videos"
    OUTPUT_DIR = r"E:\yangjinyu\test\outputs"

    START_FRAC = 1 / 4  # 可以改成 1/10
    END_FRAC = 3 / 4  # 可以改成 9/10

    batch_extract_segments(INPUT_DIR, OUTPUT_DIR, START_FRAC, END_FRAC)
