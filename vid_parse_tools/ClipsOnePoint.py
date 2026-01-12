import os
import subprocess

VIDEO_EXTS = ['.mp4', '.mov', '.mkv', '.webm']

def get_video_duration(filepath):
    """获取视频总时长（单位：秒）"""
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of",
        "default=noprint_wrappers=1:nokey=1", filepath
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    try:
        return float(result.stdout.strip())
    except:
        return None

def split_video_at_cut_time(filepath, output_dir, cut_time):
    """将视频按指定时间切割为前段和后段，使用GPU编码"""
    duration = get_video_duration(filepath)
    if duration is None:
        print(f"❌ 获取视频时长失败：{filepath}")
        return

    if cut_time <= 0 or cut_time >= duration:
        print(f"❌ 无效切割点（{cut_time}s），视频总长为 {duration:.2f}s")
        return

    filename = os.path.splitext(os.path.basename(filepath))[0]
    part1 = os.path.join(output_dir, f"{filename}_part1.mp4")
    part2 = os.path.join(output_dir, f"{filename}_part2.mp4")

    # 前半段切割（0 ~ cut_time）
    cmd1 = [
        "ffmpeg", "-y", "-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu",
        "-ss", "0", "-t", str(cut_time), "-i", filepath,
        "-vf", "format=yuv420p",
        "-c:v", "h264_nvenc", "-preset", "fast", "-cq", "23",
        "-c:a", "aac", "-b:a", "192k", part1
    ]

    # 后半段切割（cut_time ~ end）
    cmd2 = [
        "ffmpeg", "-y", "-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu",
        "-ss", str(cut_time), "-i", filepath,
        "-vf", "format=yuv420p",
        "-c:v", "h264_nvenc", "-preset", "fast", "-cq", "23",
        "-c:a", "aac", "-b:a", "192k", part2
    ]

    print(f"🎬 正在处理: {os.path.basename(filepath)}")
    subprocess.run(cmd1)
    subprocess.run(cmd2)
    print(f"✅ 切割完成: {os.path.basename(filepath)}")


def batch_split_videos(input_dir, output_dir, cut_time):
    """批量处理目录下所有视频"""
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.startswith("._"):
            continue
        if any(fname.lower().endswith(ext) for ext in VIDEO_EXTS):
            full_path = os.path.join(input_dir, fname)
            split_video_at_cut_time(full_path, output_dir, cut_time)

if __name__ == "__main__":
    input_dir = r"E:\yangjinyu\test\input_videos"  # 替换为你的视频目录
    output_dir = r"E:\yangjinyu\test\outputs"  # 替换为输出目录

    cut_time = 15  # 设置切割时间（单位：秒）

    batch_split_videos(input_dir, output_dir, cut_time)
