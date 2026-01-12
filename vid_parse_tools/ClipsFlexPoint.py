import os
import subprocess
import json

# 设置你的视频文件所在目录
VIDEO_DIR = r"G:\ShareVideo\vid_share\vid_resource\YT\vid_for_cut"

# 设置输出目录
OUTPUT_DIR = r"G:\ShareVideo\vid_share\vid_resource\YT\clips"

# 支持的视频扩展名
VIDEO_EXTS = [".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm"]

# 视频切割策略参数（单位：秒）
MIN_DURATION = 1800    # 小于 30 分钟跳过
FIXED_CLIP_DURATION = 1800  # 分段长度（30 分钟）
MAX_DURATION = 5400    # 超过 90 分钟分为两段

def need_format_yuv420p(filepath):
    """判断是否需要添加 format=yuv420p 滤镜"""
    try:
        result = subprocess.run([
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=pix_fmt",
            "-of", "json", filepath
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        info = json.loads(result.stdout)
        pix_fmt = info["streams"][0]["pix_fmt"]
        return pix_fmt != "yuv420p"
    except Exception as e:
        print(f"⚠️ 检测像素格式失败：{e}")
        return True  # 如果检测失败，默认添加

def split_video_with_ffmpeg(filepath, output_base_dir):
    """使用 ffmpeg 将单个视频按策略切割为多段"""
    try:
        filename = os.path.splitext(os.path.basename(filepath))[0]

        # 获取视频总时长
        result = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration", "-of",
            "default=noprint_wrappers=1:nokey=1", filepath
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        duration = float(result.stdout.strip())
        if duration <= MIN_DURATION:
            print(f"⏭️ 跳过：{filename}（时长 {duration:.2f}s 小于最小处理时长）")
            return

        # 创建输出目录
        output_dir = os.path.join(output_base_dir, filename)
        os.makedirs(output_dir, exist_ok=True)

        # 判断是否需要添加 format=yuv420p
        needs_format = need_format_yuv420p(filepath)
        format_filter = ["-vf", "format=yuv420p"] if needs_format else []

        # 分段切割逻辑
        if duration <= MAX_DURATION:
            clip_duration = FIXED_CLIP_DURATION
            for i, start in enumerate(range(0, int(duration), clip_duration)):
                end = min(start + clip_duration, int(duration))
                output_path = os.path.join(output_dir, f"{filename}_part{i + 1}.mp4")
                command = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-ss", str(start), "-i", filepath, "-t", str(end - start),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                    "-c:a", "aac"
                ] + format_filter + [output_path]
                subprocess.run(command, check=True)
        else:
            half = int(duration / 2)
            for i, start in enumerate([0, half]):
                end = min(start + half, int(duration))
                output_path = os.path.join(output_dir, f"{filename}_part{i + 1}.mp4")
                command = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-ss", str(start), "-i", filepath, "-t", str(end - start),
                    "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23",
                    "-c:a", "aac"
                ] + format_filter + [output_path]
                subprocess.run(command, check=True)

        print(f"✅ 成功切割：{filename}")

    except Exception as e:
        print(f"❌ 切割失败：{filepath}, 错误：{e}")

def batch_split_videos(input_dir, output_dir):
    """批量切割目录下的视频文件，输出到独立目录"""
    for fname in os.listdir(input_dir):
        if fname.startswith("._"):
            continue
        if any(fname.lower().endswith(ext) for ext in VIDEO_EXTS):
            full_path = os.path.join(input_dir, fname)
            split_video_with_ffmpeg(full_path, output_dir)

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    batch_split_videos(VIDEO_DIR, OUTPUT_DIR)
