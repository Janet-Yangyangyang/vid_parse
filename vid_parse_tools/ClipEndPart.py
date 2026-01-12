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

def extract_tail_segment(filepath, output_dir, clip_duration):
    """从视频结尾截取固定时长片段"""
    total_duration = get_video_duration(filepath)
    if total_duration is None:
        print(f"❌ 无法获取视频时长: {filepath}")
        return

    if clip_duration <= 0 or clip_duration > total_duration:
        print(f"⚠️ 无效的截取时长: {clip_duration}s 超出视频总长 {total_duration:.2f}s")
        return

    start_time = total_duration - clip_duration
    filename = os.path.splitext(os.path.basename(filepath))[0]
    output_path = os.path.join(output_dir, f"{filename}_tail_{int(start_time)}s_{int(clip_duration)}s.mp4")

    cmd = [
        "ffmpeg", "-y",
        "-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu",
        "-ss", str(start_time), "-t", str(clip_duration),
        "-i", filepath,
        "-vf", "format=yuv420p",
        "-c:v", "h264_nvenc", "-preset", "fast", "-cq", "23",
        "-c:a", "aac", "-b:a", "192k",
        output_path
    ]

    print(f"🎞️ 正在处理: {os.path.basename(filepath)}")
    subprocess.run(cmd)
    print(f"✅ 已保存: {output_path}")

def batch_extract_tail(input_dir, output_dir, clip_duration):
    """批量截取每个视频结尾部分"""
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.startswith("._"):
            continue
        if any(fname.lower().endswith(ext) for ext in VIDEO_EXTS):
            filepath = os.path.join(input_dir, fname)
            extract_tail_segment(filepath, output_dir, clip_duration)

if __name__ == "__main__":
    # 🚨 下面这几个路径和参数请根据你自己的需求修改
    # INPUT_DIR = r"E:\yangjinyu\test\input_videos"       # 输入视频目录
    # OUTPUT_DIR = r"E:\yangjinyu\test\outputs"           # 输出目录
    # INPUT_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\BritishNotoriousFoodie\full"       # 输入视频目录
    # OUTPUT_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\BritishNotoriousFoodie\endings"           # 输出目录
    # INPUT_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\LebanonAbir"
    # OUTPUT_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\LebanonAbir\endings"
    # INPUT_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\Japanyumuken_gourmet_japan"
    # OUTPUT_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\Japanyumuken_gourmet_japan\endings"
    INPUT_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\IndiaTheFlavorQueen"
    OUTPUT_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\IndiaTheFlavorQueen\endings"

    clip_duration = 5  # 从结尾截取 n 秒的视频

    batch_extract_tail(INPUT_DIR, INPUT_DIR, clip_duration)
