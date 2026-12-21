import argparse
import glob
import os
import subprocess
import sys
import time
import urllib.request
import cv2
import numpy as np
import torch
from spandrel import ModelLoader

BASE = "https://github." + "com/xinntao/Real-ESRGAN/releases/download/"

MODELS = {
    "fast_clean": (
        BASE + "v0.2.5.0/realesr-animevideov3.pth",
        "realesr-animevideov3.pth",
    ),
    "general_x2": (
        BASE + "v0.2.1/RealESRGAN_x2plus.pth",
        "RealESRGAN_x2plus.pth",
    ),
    "realistic_hd": (
        BASE + "v0.1.0/RealESRGAN_x4plus.pth",
        "RealESRGAN_x4plus.pth",
    ),
}


def get_fps(video_path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    res = subprocess.check_output(cmd).decode().strip()
    if "/" in res:
        num, den = map(int, res.split("/"))
        return num / den if den else 30.0
    return float(res) if res else 30.0


def apply_postprocess(img, sharpen, denoise, contrast, saturation):
    if denoise > 0:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=denoise * 12, sigmaSpace=denoise * 12)
    if contrast != 1.0 or saturation != 1.0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * contrast, 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 2.5)
        img = cv2.addWeighted(img, 1.0 + sharpen, blur, -sharpen, 0)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="fast_clean", choices=list(MODELS.keys()))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--sharpen", type=float, default=0.20)
    parser.add_argument("--denoise", type=int, default=3)
    parser.add_argument("--contrast", type=float, default=1.04)
    parser.add_argument("--saturation", type=float, default=1.05)
    parser.add_argument("--crf", type=int, default=17)
    parser.add_argument("--out", default="upgraded_video.mp4")
    args = parser.parse_args()

    os.makedirs("work_in", exist_ok=True)
    os.makedirs("work_out", exist_ok=True)

    print("1/4 Скачивание видео...", flush=True)
    req = urllib.request.Request(args.url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open("input.mp4", "wb") as f:
        f.write(resp.read())

    fps = get_fps("input.mp4")
    print(f"Определен FPS: {fps:.2f}", flush=True)

    model_url, model_file = MODELS[args.model]
    if not os.path.exists(model_file):
        print(f"2/4 Загрузка модели {args.model}...", flush=True)
        urllib.request.urlretrieve(model_url, model_file)

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    model = ModelLoader().load_from_file(model_file).to(device).eval()
    if use_cuda:
        model = model.half()

    print("3/4 Распаковка кадров...", flush=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", "input.mp4", "-qscale:v", "2", "-vsync", "0", "work_in/f%08d.jpg"],
        check=True,
    )

    frames = sorted(glob.glob("work_in/*.jpg"))
    total = len(frames)
    print(f"Всего кадров: {total}. Запуск GPU-обработки (FP16)...", flush=True)
    t0 = time.time()

    with torch.inference_mode():
        for idx, fpath in enumerate(frames, 1):
            img = cv2.imread(fpath)
            h, w = img.shape[:2]

            # Для тяжелых x2/x4 моделей на 1080p подаем оптимизированный вход, чтобы избежать 4K-тормозов
            proc_img = img
            if args.model in ("general_x2", "realistic_hd") and max(h, w) > 1080:
                proc_img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)

            tensor = (
                torch.from_numpy(proc_img)
                .permute(2, 0, 1)
                .float()
                .div(255.0)
                .unsqueeze(0)
                .to(device)
            )
            if use_cuda:
                tensor = tensor.half()

            out_tensor = model(tensor)
            out_img = (
                out_tensor.squeeze(0)
                .float()
                .clamp(0, 1)
                .mul(255.0)
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            target_w = int(w * args.scale)
            target_h = int(h * args.scale)
            target_w -= target_w % 2
            target_h -= target_h % 2

            if out_img.shape[1] != target_w or out_img.shape[0] != target_h:
                out_img = cv2.resize(out_img, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

            out_img = apply_postprocess(
                out_img, args.sharpen, args.denoise, args.contrast, args.saturation
            )

            out_path = fpath.replace("work_in", "work_out")
            cv2.imwrite(out_path, out_img, [cv2.IMWRITE_JPEG_QUALITY, 96])

            if idx % 50 == 0 or idx == total:
                elapsed = time.time() - t0
                speed = idx / elapsed if elapsed > 0 else 0
                eta = (total - idx) / speed if speed > 0 else 0
                pct = (idx / total) * 100
                print(f"Прогресс: {idx}/{total} ({pct:.1f}%) | Скорость: {speed:.1f} кадр/с | Осталось: ~{int(eta)} сек", flush=True)

    print("4/4 Сборка итогового видео со звуком...", flush=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-r",
            str(fps),
            "-i",
            "work_out/f%08d.jpg",
            "-i",
            "input.mp4",
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-crf",
            str(args.crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            args.out,
        ],
        check=True,
    )
    print(f"ГОТОВО! Итоговый файл: {args.out}", flush=True)


if __name__ == "__main__":
    main()
