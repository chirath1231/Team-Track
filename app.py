"""Standalone GUI for the TeamTrack player/ball video analyzer.

Loads an already-trained YOLO player-detector checkpoint (produced by
TeamTrack_performance_analyser.ipynb) and launches the same Gradio interface
that notebook builds in-Colab, but as a normal local script with no
Google Drive / Colab dependency.

Usage:
    python app.py --player-weights path/to/best.pt
    python app.py --player-weights best.pt --ball-weights ball_best.pt --share

Run `python app.py --help` for all options.
"""

import argparse
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

TMP_DIR = Path(tempfile.mkdtemp(prefix="teamtrack_gui_"))


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()
    return width, height, fps


def message_figure(message):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontsize=11, color="#B00020")
    ax.axis("off")
    fig.tight_layout()
    return fig


def run_player_analysis(video_path, player_model, device, conf, imgsz, max_frames):
    width, height, fps = open_video(video_path)
    out_path = TMP_DIR / "player_tracked.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    rows = []
    results_stream = player_model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker="botsort.yaml",
        conf=conf,
        iou=0.5,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    for frame_index, result in enumerate(results_stream):
        if frame_index >= max_frames:
            break
        writer.write(result.plot())
        if result.boxes is None or result.boxes.id is None:
            continue
        track_ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        for track_id, (x1, y1, x2, y2) in zip(track_ids, boxes):
            rows.append({
                "frame": frame_index + 1,
                "track_id": int(track_id),
                "foot_x_px": float((x1 + x2) / 2),
                "foot_y_px": float(y2),
            })
    writer.release()

    player_tracks = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    if player_tracks.empty:
        ax.text(0.5, 0.5, "No players detected", ha="center", va="center")
    else:
        distances = []
        for track_id, group in player_tracks.sort_values("frame").groupby("track_id"):
            dx = group["foot_x_px"].diff()
            dy = group["foot_y_px"].diff()
            distances.append({
                "player": f"Player {track_id}",
                "distance_px": float(np.sqrt(dx ** 2 + dy ** 2).fillna(0).sum()),
            })
        dist_df = pd.DataFrame(distances).sort_values("distance_px", ascending=False).head(10)
        ax.bar(dist_df["player"], dist_df["distance_px"], color="#2E86AB")
        ax.set_ylabel("Distance covered (px)")
        ax.set_title("Top players by distance covered")
        plt.xticks(rotation=45, ha="right")
    fig.tight_layout()

    return str(out_path), fig


def run_ball_analysis(video_path, ball_model, ball_classes, device, imgsz, max_frames, pixels_per_meter=0):
    width, height, fps = open_video(video_path)
    out_path = TMP_DIR / "ball_tracked.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    rows = []
    results_stream = ball_model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        classes=ball_classes,
        conf=0.10,
        iou=0.5,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    for frame_index, result in enumerate(results_stream):
        if frame_index >= max_frames:
            break
        writer.write(result.plot())
        if result.boxes is None or len(result.boxes) == 0:
            continue
        confidences = result.boxes.conf.cpu().numpy()
        best_index = int(np.argmax(confidences))
        x1, y1, x2, y2 = result.boxes.xyxy.cpu().numpy()[best_index]
        rows.append({
            "frame": frame_index + 1,
            "time_s": frame_index / fps,
            "ball_x_px": float((x1 + x2) / 2),
            "ball_y_px": float((y1 + y2) / 2),
            "confidence": float(confidences[best_index]),
        })
    writer.release()

    ball_tracks = pd.DataFrame(rows)
    speed_fig, speed_ax = plt.subplots(figsize=(8, 5))
    path_fig, path_ax = plt.subplots(figsize=(8, 5))

    if ball_tracks.empty:
        message = "No ball detected. Try a closer/clearer clip or train a custom ball detector."
        speed_ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
        path_ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
        speed_ax.axis("off")
        path_ax.axis("off")
    else:
        ball_tracks = ball_tracks.sort_values("frame").reset_index(drop=True)
        frame_gap = ball_tracks["frame"].diff()
        dx = ball_tracks["ball_x_px"].diff()
        dy = ball_tracks["ball_y_px"].diff()
        dt = ball_tracks["time_s"].diff().replace(0, np.nan)
        speed_px_s = np.sqrt(dx ** 2 + dy ** 2) / dt
        speed_px_s = speed_px_s.where(frame_gap <= 2).rolling(5, min_periods=1).median().fillna(0)

        if pixels_per_meter and pixels_per_meter > 0:
            speed_values = (speed_px_s / pixels_per_meter) * 3.6
            speed_label = "Estimated ball speed (km/h)"
        else:
            speed_values = speed_px_s
            speed_label = "Ball speed (px/s)"

        speed_ax.plot(ball_tracks["time_s"], speed_values, color="#E63946", linewidth=2)
        speed_ax.set_xlabel("Time (s)")
        speed_ax.set_ylabel(speed_label)
        speed_ax.set_title("Ball speed over time")
        speed_ax.grid(alpha=0.25)

        path_ax.plot(ball_tracks["ball_x_px"], ball_tracks["ball_y_px"], color="#F4A261", linewidth=2)
        path_ax.scatter(ball_tracks["ball_x_px"].iloc[0], ball_tracks["ball_y_px"].iloc[0], color="green", s=60, label="Start")
        path_ax.scatter(ball_tracks["ball_x_px"].iloc[-1], ball_tracks["ball_y_px"].iloc[-1], color="red", s=60, label="End")
        path_ax.set_xlim(0, width)
        path_ax.set_ylim(height, 0)
        path_ax.set_title("Ball movement path")
        path_ax.set_xlabel("Horizontal position (px)")
        path_ax.set_ylabel("Vertical position (px)")
        path_ax.legend()

    speed_fig.tight_layout()
    path_fig.tight_layout()
    return str(out_path), speed_fig, path_fig


def build_demo(player_model, ball_model, ball_classes, device, conf, imgsz, max_frames):
    def process_video(video_path, pixels_per_meter):
        if video_path is None:
            raise gr.Error("Please upload a football video first.")
        player_video, player_bar_fig = run_player_analysis(video_path, player_model, device, conf, imgsz, max_frames)
        ball_video, ball_speed_fig, ball_path_fig = run_ball_analysis(
            video_path, ball_model, ball_classes, device, imgsz, max_frames, pixels_per_meter
        )
        return player_video, player_bar_fig, ball_video, ball_speed_fig, ball_path_fig

    with gr.Blocks(title="TeamTrack Video Analyzer") as demo:
        gr.Markdown("# ⚽ TeamTrack Football Video Analyzer")
        gr.Markdown(
            "Upload a football clip and click **Analyze**. Player movement, ball speed, and "
            "ball path are shown separately. Without calibration, distances and speeds are in pixels."
        )

        with gr.Row():
            video_input = gr.Video(label="Upload football video", sources=["upload"])
            pixel_scale_input = gr.Number(
                label="Pixels per meter (optional — enables real ball speed in km/h)",
                value=0,
            )
        analyze_btn = gr.Button("Analyze", variant="primary")

        with gr.Tabs():
            with gr.Tab("👥 Player Tracking"):
                player_video_out = gr.Video(label="Player-tracked video")
                player_bar_out = gr.Plot(label="Player distance covered")

            with gr.Tab("⚡ Ball Speed"):
                ball_speed_video_out = gr.Video(label="Ball-tracked video")
                ball_speed_plot_out = gr.Plot(label="Ball speed over time")

            with gr.Tab("📍 Ball Path"):
                ball_path_plot_out = gr.Plot(label="Ball trajectory")

        analyze_btn.click(
            fn=process_video,
            inputs=[video_input, pixel_scale_input],
            outputs=[
                player_video_out, player_bar_out,
                ball_speed_video_out, ball_speed_plot_out,
                ball_path_plot_out,
            ],
        )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="TeamTrack standalone video analyzer GUI")
    parser.add_argument("--player-weights", required=True, help="Path to trained player-detector .pt (e.g. runs/soccer_side_yolo11n_safe/weights/best.pt)")
    parser.add_argument("--ball-weights", default=None, help="Path to a custom ball-detector .pt. If omitted, falls back to pretrained COCO sports-ball detection.")
    parser.add_argument("--conf", type=float, default=0.25, help="Player detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=512, help="Inference image size")
    parser.add_argument("--max-frames", type=int, default=1500, help="Max frames to process per uploaded video")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    return parser.parse_args()


def main():
    args = parse_args()

    player_weights = Path(args.player_weights)
    if not player_weights.exists():
        raise FileNotFoundError(f"Player weights not found: {player_weights}")

    device = 0 if torch.cuda.is_available() else "cpu"
    print("Device:", "cuda:0" if device == 0 else "cpu")

    player_model = YOLO(str(player_weights))

    if args.ball_weights and Path(args.ball_weights).exists():
        ball_model = YOLO(str(args.ball_weights))
        ball_classes = None
        print("Using custom ball detector:", args.ball_weights)
    else:
        ball_model = YOLO("yolo11n.pt")
        ball_classes = [32]  # COCO 'sports ball'
        print("No custom ball detector provided; using pretrained COCO sports-ball detection.")

    demo = build_demo(player_model, ball_model, ball_classes, device, args.conf, args.imgsz, args.max_frames)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
