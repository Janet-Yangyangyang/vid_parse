import os
import subprocess
import csv

# G:\ShareVideo\vid_share\工作流素材\搞笑集锦
# G:\ShareVideo\vid_share\工作流素材\ASMR\ASMR AI\short
# G:\ShareVideo\vid_share\工作流素材\ASMR\ASMR AI\long
# G:\ShareVideo\vid_share\工作流素材\ASMR\ASMR调酒
# G:\ShareVideo\vid_share\工作流素材\ASMR\ASMR做菜\视频
# G:\ShareVideo\vid_share\工作流素材\鱼乐嗨放无极限\你好星期六\FULLHelloSaturday
# G:\ShareVideo\vid_share\工作流素材\鱼乐嗨放无极限\你好星期六\FULLSuShe
# G:\ShareVideo\vid_share\工作流素材\鱼乐嗨放无极限\歌手2025纯享\EP1
# E:\yangjinyu\dl_temp_save\地球村特色菜\LebanonAbir

# 设置你的视频文件所在目录
VIDEO_DIR = r"E:\yangjinyu\dl_temp_save\地球村特色菜\LebanonAbir"  # 替换为你自己的路径

def get_duration(filepath):
    """通过 ffprobe 获取视频时长（秒）"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", filepath],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT
        )
        return float(result.stdout)
    except:
        return None

# 支持的视频扩展名
video_exts = [".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm"]

# 收集视频时长
video_durations = []
for fname in os.listdir(VIDEO_DIR):
    if any(fname.lower().endswith(ext) for ext in video_exts):
        full_path = os.path.join(VIDEO_DIR, fname)
        duration = get_duration(full_path)
        if duration:
            video_durations.append({
                "file_name": fname,
                "duration_sec": round(duration, 2)
            })

# 输出为 CSV 文件
csv_path = os.path.join(VIDEO_DIR, "video_durations.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=["file_name", "duration_sec"])
    writer.writeheader()
    writer.writerows(video_durations)

print(f"✅ 已生成视频时长信息 CSV 文件：{csv_path}")


