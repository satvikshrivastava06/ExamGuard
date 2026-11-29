"""Download face detection (YuNet) and recognition (SFace) ONNX models."""
import argparse
import sys
import urllib.request
from pathlib import Path

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_DEST = Path("models/face_detection_yunet_2023mar.onnx")

SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
    "face_recognition_sface_2021dec.onnx"
)
SFACE_DEST = Path("models/face_recognition_sface_2021dec.onnx")


def download_file(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest} ...")
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"Saved {dest} ({dest.stat().st_size} bytes)")
        return True
    except Exception as exc:
        print(f"Download failed: {exc}\nFetch manually from {url} into {dest}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description="Download YuNet detection and SFace recognition models.")
    parser.add_argument("--detector", action="store_true", help="Download YuNet detector ONNX model (~230 KB)")
    parser.add_argument("--recognition", action="store_true", help="Download SFace recognizer ONNX model (~36 MB)")
    parser.add_argument("--all", action="store_true", help="Download both models")
    args = parser.parse_args()

    download_all = args.all or (not args.detector and not args.recognition)
    if download_all or args.detector:
        download_file(YUNET_URL, YUNET_DEST)
    if download_all or args.recognition:
        download_file(SFACE_URL, SFACE_DEST)


if __name__ == "__main__":
    main()
