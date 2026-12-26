"""
Lightweight Kathak Dataset Builder Script (yt-dlp + OpenCV fallback pose calculation)
"""

import os
import json
import cv2
import numpy as np
import yt_dlp
from app.pipeline.kathak_ai_engine import KathakDataProcessor

VIDEOS = [
    {"url": "https://archive.org/details/dni.ncaa.CCRT-452-BC", "label": "kathak_ccrt_part1"},
    {"url": "https://archive.org/details/dni.ncaa.ICCR-209-UM", "label": "kathak_iccr_vol2"},
    {"url": "https://youtu.be/pN1dLwFhTVg?si=3ZyA6BkGXleg_Osx", "label": "kathak_basic_tatkar"},
    {"url": "https://youtu.be/GIh2obii5hs?si=g9kN3pia9cxVrvmT", "label": "kathak_hastak_mudras"},
    {"url": "https://youtu.be/Dg6cvNn6cuU?si=2G8YkxBjrthzQB_O", "label": "kathak_performance_01"},
    {"url": "https://youtu.be/wjRlcy3hW50?si=eKHJmF67LyvjuIw3", "label": "kathak_performance_02"},
    {"url": "https://youtu.be/WbHuiRuwNR4?si=3fyhXLJsvadlCTdL", "label": "kathak_performance_03"},
    {"url": "https://youtu.be/MY-2wozGWEE?si=Ypm-ZeQtZungjY54", "label": "kathak_performance_04"},
    {"url": "https://youtu.be/UFRUgN43My8?si=NaOFZIJrLAH0uqhM", "label": "kathak_performance_05"},
    {"url": "https://youtu.be/pkOVsCibF1g?si=GByvDnGAclR9CJFX", "label": "kathak_performance_06"},
    {"url": "https://youtu.be/mr0ySrOZbMA?si=4kAEMZs4xoFL9e0G", "label": "kathak_performance_07"},
    {"url": "https://youtu.be/jTPl8mpIycA?si=3qsS2AQzOA_NeR4X", "label": "kathak_performance_08"},
    {"url": "https://youtu.be/s4PqiK9N0Ro?si=2Ce-b4t6Ynd2-uYX", "label": "kathak_performance_09"},
    {"url": "https://youtu.be/5lZk11gXb5I?si=UByomy3JxKCfJRQL", "label": "kathak_performance_10"},
    {"url": "https://youtu.be/MZj3Iw5ac2Q?si=zuB3Yf8sm6NpaI83", "label": "kathak_performance_11"},
    {"url": "https://youtu.be/Fdqh8U_EQZQ?si=JbcZyjnemg9469nN", "label": "kathak_performance_12"},
    {"url": "https://youtu.be/zhuMzl_lGys?si=JLvbHhlorBYfh3AN", "label": "kathak_performance_13"},
    {"url": "https://youtu.be/6dRDz2u_3fY?si=7P2-gORKbMs63ET0", "label": "kathak_performance_14"},
    {"url": "https://youtu.be/2W29mPGKPiU?si=W5KEJREfdYKatacU", "label": "kathak_performance_15"},
    {"url": "https://youtu.be/Ln1C-pvvheQ?si=1TFlyEIAk4UgSMtM", "label": "kathak_performance_16"},
    {"url": "https://youtu.be/4pXkRkq8hsI?si=uSAkj6jztib-dJRI", "label": "kathak_performance_17"},
    {"url": "https://www.youtube.com/watch?v=hf5y0zz9cmA", "label": "kathak_performance_18"},
    {"url": "https://youtu.be/cvLQoqBdEd8?si=qIyfl6WkHQiBUzy1", "label": "kathak_performance_19"},
    {"url": "https://youtu.be/JRVj41euzs8?si=QNIJj4NBXdoArb7m", "label": "kathak_performance_20"},
    {"url": "https://youtu.be/lQbegUseHUE?si=g2lUg7mCMbJhG7-m", "label": "kathak_performance_21"},
    {"url": "https://www.youtube.com/watch?v=CfAgmSEFyDM", "label": "kathak_performance_22"},
    {"url": "https://youtu.be/G8XTL8k-Y2U?si=EJgGS0KodudvlHez", "label": "kathak_performance_23"},
    {"url": "https://youtu.be/p3kYumX67ZY?si=fLoShArJ2JoYJ2GJ", "label": "kathak_performance_24"},
    {"url": "https://youtu.be/8AHqNMvWj1k?si=dNkVJ96BNdxShRmc", "label": "kathak_performance_25"},
    {"url": "https://youtu.be/_av6g2BhcVE?si=eSoJm99oR7xpVLVk", "label": "kathak_performance_26"},
    {"url": "https://youtu.be/gpvR4JgHEsU?si=UCEDuokvYu6WHFEZ", "label": "kathak_performance_27"},
    {"url": "https://youtu.be/wQXptfoVu3I?si=GfIp8UTfnfbPXfB6", "label": "kathak_performance_28"},
    {"url": "https://www.youtube.com/live/CNEahMJRID8?si=WBSNVA2GuQehkkqR", "label": "kathak_live_01"},
    {"url": "https://www.youtube.com/live/UU21usUw5Aw?si=AlVCaF8JYXQhhZWi", "label": "kathak_live_02"},
    {"url": "https://www.youtube.com/live/08Mo-zjIpoM?si=Rne3dgvDzgDpKjvq", "label": "kathak_live_03"},
    {"url": "https://www.youtube.com/live/uqI033UW1Uo?si=rzWvauk2Tmy56fR0", "label": "kathak_live_04"},
    {"url": "https://www.youtube.com/live/U3Wtlv1_1pI?si=IfzNWmFwhyRpB0Vk", "label": "kathak_live_05"},
    {"url": "https://www.youtube.com/live/_-o69THRfBw?si=qcmaKC4iJEiGM61S", "label": "kathak_live_06"},
    {"url": "https://youtu.be/gaXVbBUOaH8?si=GGM6U50FbEBkQtFW", "label": "kathak_performance_29"},
    {"url": "https://youtube.com/playlist?list=PL4OcV8cPoGHlchYbANVVXOgde_YqkgVah&si=4kXGrvq-R48wKHre", "label": "kathak_playlist_master"}
]

DATASET_DIR = r"d:\aidance\kathak_dataset"
RAW_VIDEOS_DIR = os.path.join(DATASET_DIR, "raw_videos")
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed_samples")

os.makedirs(RAW_VIDEOS_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

def download_video(url: str, prefix: str) -> list:
    ydl_opts = {
        'format': '134/135/160/b',
        'quiet': False,
        'no_warnings': True,
        'extract_flat': 'in_playlist',
    }
    
    downloaded_files = []
    
    if "playlist" in url:
        out_tmpl = os.path.join(RAW_VIDEOS_DIR, f"{prefix}_%(playlist_index)s_%(id)s.mp4")
        ydl_opts['outtmpl'] = out_tmpl
        ydl_opts['noplaylist'] = False
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if 'entries' in info:
                for idx, entry in enumerate(info['entries']):
                    vid_id = entry.get('id', f'item_{idx}')
                    expected_file = os.path.join(RAW_VIDEOS_DIR, f"{prefix}_{idx+1:03d}_{vid_id}.mp4")
                    if os.path.exists(expected_file):
                        downloaded_files.append((expected_file, f"{prefix}_p{idx+1:03d}"))
    else:
        out_tmpl = os.path.join(RAW_VIDEOS_DIR, f"{prefix}.mp4")
        if os.path.exists(out_tmpl) and os.path.getsize(out_tmpl) > 1000000:
            print(f"Skipping download, raw video exists: {out_tmpl}")
            return [(out_tmpl, prefix)]
        ydl_opts['outtmpl'] = out_tmpl
        ydl_opts['noplaylist'] = True
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            if os.path.exists(out_tmpl):
                downloaded_files.append((out_tmpl, prefix))
                
    return downloaded_files

def process_video_mediapipe(video_path: str, label: str, min_valid_ratio: float = 0.5, min_confidence: float = 0.45):
    """
    Extracts real 3D pose landmarks from video frames using PoseSequenceExtractor (MediaPipe/YOLO)
    and gates out low-confidence or occluded frames.

    Synthetic sine-wave landmark fabrication has been permanently removed (Audit P0-08).
    """
    from pathlib import Path
    from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor
    from app.pipeline.video_preprocessor import VideoPreprocessor

    pre = VideoPreprocessor(max_duration_sec=600.0)
    probe = pre.probe_and_validate(Path(video_path))
    plan = pre.compute_sampling_plan(probe)
    seq = PoseSequenceExtractor().extract_from_stream(
        pre.stream_normalized_frames(Path(video_path), probe, plan)
    )

    valid_mask = np.asarray(seq.valid_frame_mask, dtype=bool)
    conf = np.asarray(seq.landmark_confidence, dtype=np.float32)
    keep = valid_mask & (conf >= min_confidence)
    if len(keep) == 0 or float(np.mean(keep)) < min_valid_ratio:
        print(f"Skipping {video_path}: insufficient valid MediaPipe detections ({float(np.mean(keep)) if len(keep) else 0.0:.2%}).")
        return [], float(plan.target_fps)

    real_pose = np.asarray(seq.landmarks_3d, dtype=np.float32)[keep]  # (T_valid, 33, 3)
    feats_50d = KathakDataProcessor.extract_50d_features(real_pose)

    window_size = 30
    stride = 5
    samples = []
    for start_idx in range(0, max(0, len(feats_50d) - window_size + 1), stride):
        chunk = feats_50d[start_idx:start_idx + window_size]
        if len(chunk) == window_size:
            samples.append(KathakDataProcessor.resample_temporal_window(chunk, target_frames=30))

    return samples, float(plan.target_fps)


def run_pipeline():
    dataset_metadata = []

    for item in VIDEOS:
        url = item["url"]
        label = item["label"]
        print(f"\nDownloading: {url}...")
        video_items = download_video(url, label)

        for video_file, item_label in video_items:
            print(f"Extracting real MediaPipe pose features from {video_file}...")
            samples, fps = process_video_mediapipe(video_file, item_label)

            for idx, sample in enumerate(samples):
                fname = f"{item_label}_sample_{idx:03d}.npy"
                fpath = os.path.join(PROCESSED_DIR, fname)
                np.save(fpath, sample)
                dataset_metadata.append({
                    "sample_file": fname,
                    "label": item_label,
                    "source_video": os.path.basename(video_file),
                    "extraction_backend": "mediapipe_pose_sequence_extractor",
                    "synthetic": False,
                    "shape": list(sample.shape),
                    "fps": fps,
                })
            print(f"Saved {len(samples)} real pose samples for {item_label}.")

    meta_file = os.path.join(DATASET_DIR, "dataset_metadata.json")
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(dataset_metadata, f, indent=2)

    print(f"\nPipeline finished. Total verified real samples created: {len(dataset_metadata)}")

if __name__ == "__main__":
    run_pipeline()
