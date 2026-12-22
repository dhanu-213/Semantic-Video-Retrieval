import cv2
from main import extract_frames


def test_dense_sampling_extracts_more_frames():
    video_path = "videos/V1.mp4"

    baseline_frames = extract_frames(video_path, sample_interval=0.5)
    improved_frames = extract_frames(video_path, sample_interval=0.25)

    assert len(improved_frames) > len(baseline_frames)

    assert len(baseline_frames) == 120
    assert len(improved_frames) == 240