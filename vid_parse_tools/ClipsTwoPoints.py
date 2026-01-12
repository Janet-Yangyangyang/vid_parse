import os
import subprocess

VIDEO_EXTS = ['.mp4', '.mov', '.mkv', '.webm']

def get_video_duration(filepath):
    """获取视频总时长（秒）"""
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of",
        "default=noprint_wrappers=1:nokey=1", filepath
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    try:
        return float(result.stdout.strip())
    except:
        return None

def extract_middle_segment(filepath, output_dir, start_time, duration):
    """从视频中截取指定的中间段落"""
    total_duration = get_video_duration(filepath)
    if total_duration is None:
        print(f"❌ 无法获取视频时长: {filepath}")
        return

    if start_time < 0 or start_time + duration > total_duration:
        print(f"⚠️ 无效的截取范围: 开始 {start_time}s + 时长 {duration}s 超出视频总长 {total_duration:.2f}s")
        return

    filename = os.path.splitext(os.path.basename(filepath))[0]
    output_path = os.path.join(output_dir, f"{filename}_mid_{start_time}s_{duration}s.mp4")

    cmd = [
        "ffmpeg", "-y",
        "-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu",
        "-ss", str(start_time), "-t", str(duration),
        "-i", filepath,
        "-vf", "format=yuv420p",
        "-c:v", "h264_nvenc", "-preset", "fast", "-cq", "23",
        "-c:a", "aac", "-b:a", "192k",
        output_path
    ]

    print(f"🎞️ 正在处理: {os.path.basename(filepath)}")
    subprocess.run(cmd)
    print(f"✅ 已保存: {output_path}")

def batch_extract_middle(input_dir, output_dir, start_time, duration):
    """批量截取中间部分"""
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.startswith("._"):
            continue
        if any(fname.lower().endswith(ext) for ext in VIDEO_EXTS):
            filepath = os.path.join(input_dir, fname)
            extract_middle_segment(filepath, output_dir, start_time, duration)

if __name__ == "__main__":
    # 🚨 下面这几个路径和参数请根据你自己的需求修改
    input_dir = r"E:\yangjinyu\test\input_videos"       # 输入视频目录
    output_dir = r"E:\yangjinyu\test\outputs"   # 输出目录

    start_time = 10     # 从第 60 秒开始截取
    duration = 15       # 截取 30 秒长

    batch_extract_middle(input_dir, output_dir, start_time, duration)
