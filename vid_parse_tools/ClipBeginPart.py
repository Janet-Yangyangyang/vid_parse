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

def extract_head_segment(filepath, output_dir, clip_duration_to_skip):
    """从视频开头开始截取，跳过结尾 clip_duration_to_skip 的部分"""
    total_duration = get_video_duration(filepath)
    if total_duration is None:
        print(f"❌ 无法获取视频时长: {filepath}")
        return

    effective_duration = total_duration - clip_duration_to_skip
    if effective_duration <= 0:
        print(f"⚠️ 无效的截取时长: 视频总长 {total_duration:.2f}s 小于跳过时间 {clip_duration_to_skip}s")
        return

    start_time = 0
    filename = os.path.splitext(os.path.basename(filepath))[0]
    output_path = os.path.join(output_dir, f"{filename}_head_0s_{int(effective_duration)}s.mp4")

    cmd = [
        "ffmpeg", "-y",
        "-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu",
        "-ss", str(start_time), "-t", str(effective_duration),
        "-i", filepath,
        "-vf", "format=yuv420p",
        "-c:v", "h264_nvenc", "-preset", "fast", "-cq", "23",
        "-c:a", "aac", "-b:a", "192k",
        output_path
    ]

    print(f"🎞️ 正在处理: {os.path.basename(filepath)}")
    subprocess.run(cmd)
    print(f"✅ 已保存: {output_path}")

def batch_extract_head(input_dir, output_dir, clip_duration_to_skip):
    """批量截取开头部分，排除结尾指定长度"""
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.startswith("._"):
            continue
        if any(fname.lower().endswith(ext) for ext in VIDEO_EXTS):
            filepath = os.path.join(input_dir, fname)
            extract_head_segment(filepath, output_dir, clip_duration_to_skip)

if __name__ == "__main__":
    # 🚨 根据需求修改路径与参数
    # input_dir = r"E:\yangjinyu\dl_temp_save\地球村特色菜\LebanonAbir\Full"       # 输入视频目录
    # output_dir = r"E:\yangjinyu\dl_temp_save\地球村特色菜\LebanonAbir\head_part"           # 输出目录
    input_dir = r"G:\ShareVideo\vid_share\搬运素材\DY\地球村特色菜"
    output_dir = r"G:\ShareVideo\vid_share\搬运素材\DY\地球村特色菜\head_part"

    clip_duration_to_skip = 3  # 去除视频结尾的最后 n 秒

    batch_extract_head(input_dir, output_dir, clip_duration_to_skip)
