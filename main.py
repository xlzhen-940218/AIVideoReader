import argparse
import cv2
import whisper
import subprocess
import os
import json
from ultralytics import YOLO


class VideoAnalyzer:
    def __init__(self, video_path, audio_path=None):
        self.video_path = video_path
        self.audio_path = audio_path
        self.duration, self.original_fps = self._get_video_info()
        self.config = self._get_dynamic_config(self.duration)

    def _get_video_info(self):
        """获取视频时长和原始帧率"""
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        cap.release()
        return duration, fps

    def _get_dynamic_config(self, duration_sec):
        """根据视频时长动态调整策略"""
        if duration_sec <= 60:
            return {"extract_interval_sec": 0.5, "whisper_model": "base"}
        elif duration_sec <= 600:
            return {"extract_interval_sec": 1, "whisper_model": "base"}
        else:
            return {"extract_interval_sec": 5, "whisper_model": "tiny"}

    def step1_process_vision(self, model_version='yolo26x.pt', confidence_threshold=0.5):
        """第一步：使用 YOLOv10 处理视频帧，提取目标和坐标"""
        print(f"开始视觉处理 (每 {self.config['extract_interval_sec']} 秒抽1帧, 使用 {model_version})...")

        model = YOLO(model_version)
        cap = cv2.VideoCapture(self.video_path)
        vision_timeline = []

        frame_interval = int(self.original_fps * self.config["extract_interval_sec"])
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                timestamp_sec = frame_idx / self.original_fps
                results = model(frame, verbose=False)[0]

                frame_data = {"time": round(timestamp_sec, 2), "objects": []}

                for box in results.boxes:
                    score = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    width = x2 - x1
                    height = y2 - y1

                    frame_data["objects"].append({
                        "label": class_name,
                        "score": round(score, 2),
                        "bbox": [int(x1), int(y1), int(width), int(height)]
                    })

                if frame_data["objects"]:
                    vision_timeline.append(frame_data)

            frame_idx += 1

        cap.release()
        return vision_timeline

    def step2_process_audio(self):
        """第二步：音频 -> 语音转文本 -> 时间戳"""
        print(f"开始音频处理 (使用 Whisper {self.config['whisper_model']} 模型)...")

        target_audio_path = self.audio_path
        is_temp_audio = False

        # 逻辑分支：如果未提供外部音频，或提供的路径不存在，则回退到 FFmpeg 提取
        if not target_audio_path or not os.path.exists(target_audio_path):
            print("未提供独立音频文件或文件不存在，正在利用 FFmpeg 从视频中提取音频...")
            target_audio_path = "temp_audio.wav"
            is_temp_audio = True
            command = ['ffmpeg', '-i', self.video_path, '-q:a', '0', '-map', 'a', target_audio_path, '-y', '-loglevel',
                       'error']
            subprocess.run(command)

        if not os.path.exists(target_audio_path):
            print("未检测到音频流。")
            return []

        # 加载 Whisper 模型进行识别
        model = whisper.load_model(self.config["whisper_model"])
        result = model.transcribe(target_audio_path)

        audio_timeline = []
        for segment in result["segments"]:
            audio_timeline.append({
                "start": round(segment["start"], 2),
                "end": round(segment["end"], 2),
                "text": segment["text"].strip()
            })

        # 垃圾回收：如果音频是脚本生成的临时文件，则在提取完毕后删除它。如果是外部传入的，则保留。
        if is_temp_audio and os.path.exists(target_audio_path):
            os.remove(target_audio_path)

        return audio_timeline

    def step3_merge_for_llm(self, vision_data, audio_data):
        """第三步：合并多模态数据，生成极致压缩的 JSON 文本"""
        combined_events = []

        for v in vision_data:
            v_list = []
            for obj in v["objects"]:
                v_list.append({obj['label']: {"C": [obj['bbox'][0], obj['bbox'][1]]}})
            combined_events.append({"T": v["time"], "V": v_list})

        for a in audio_data:
            combined_events.append({"T": a["start"], "A": a["text"]})

        combined_events.sort(key=lambda x: x["T"])

        prompt_context = {
            "Legend": {
                "T": "时间/秒",
                "V": "画面出现",
                "A": "语音内容",
                "C": "坐标"
            },
            "Data": combined_events
        }

        return json.dumps(prompt_context, ensure_ascii=False, separators=(',', ':'))


if __name__ == "__main__":
    # 配置命令行参数解析
    parser = argparse.ArgumentParser(description="大模型视频多模态时间线提取工具")
    parser.add_argument("-v", "--video", required=True, help="必需：输入的视频文件路径")
    parser.add_argument("-a", "--audio", required=False, help="可选：输入的音频文件路径。若不提供，将自动从视频提取")

    args = parser.parse_args()

    if os.path.exists(args.video):
        # 实例化时将命令行参数传入
        analyzer = VideoAnalyzer(video_path=args.video, audio_path=args.audio)

        vision_timeline = analyzer.step1_process_vision(model_version='yolo26x.pt', confidence_threshold=0.5)
        audio_timeline = analyzer.step2_process_audio()

        final_prompt = analyzer.step3_merge_for_llm(vision_timeline, audio_timeline)

        print("\n========== 组装完成，可发送给大模型的上下文 ==========")
        print(final_prompt)
    else:
        print(f"错误：找不到指定的视频文件 '{args.video}'")