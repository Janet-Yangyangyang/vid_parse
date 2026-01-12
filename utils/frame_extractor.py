import cv2
import os

def extract_frames_at_timestamps(video_path: str, timestamps: list, output_dir: str = None) -> dict:
    """
    从视频中按时间戳提取图像帧

    参数:
        video_path (str): 视频文件路径
        timestamps (List[int]): 需要提取帧的秒级时间点
        output_dir (str): 可选，若指定则将帧图像写入目录

    返回:
        Dict[int, ndarray]: 字典形式返回帧图像 {时间戳: 图像数组}
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_dict = {}

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for t in timestamps:
        frame_idx = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = cap.read()
        if not success:
            print(f"⚠️ 无法提取第 {t} 秒的帧")
            continue

        frame_dict[t] = frame

        if output_dir:
            out_path = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(video_path))[0]}_{t}s.jpg")
            cv2.imwrite(out_path, frame)

    cap.release()
    return frame_dict
