import argparse
import glob
import os
import subprocess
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
    "realistic_hd": (
        BASE + "v0.1.0/RealESRGAN_x4plus.pth",
        "RealESRGAN_x4plus.pth",
    ),
    "general_x2": (
        BASE + "v0.2.1/RealESRGAN_x2plus.pth",
        "RealESRGAN_x2plus.pth",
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
        img = cv2.fastNlMeansDenoisingColored(img, None, denoise, denoise, 7, 21)
    if contrast != 1.0 or saturation != 1.0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * contrast, 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        img = cv2.addWeighted(img, 1.0 + sharpen, blur, -sharpen, 0)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="fast_clean", choices=list(MODELS.keys()))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--sharpen", type=float, default=0.15)
    parser.add_argument("--denoise", type=int, default=0)
    parser.add_argument("--contrast", type=float, default=1.03)
    parser.add_argument("--saturation", type=float, default=1.05)
    parser.add_argument("--crf", type=int, default=17)
    parser.add_argument("--out", default="upgraded_video.mp4")
    args = parser.parse_args()

    os.makedirs("work_in", exist_ok=True)
    os.makedirs("work_out", exist_ok=True)

    print("1/4 Скачивание видео...")
    req = urllib.request.Request(args.url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open("input.mp4", "wb") as f:
        f.write(resp.read())

    fps = get_fps("input.mp4")
    print(f"Определен FPS: {fps:.2f}")

    model_url, model_file = MODELS[args.model]
    if not os.path.exists(model_file):
        print(f"2/4 Загрузка модели {args.model}...")
        urllib.request.urlretrieve(model_url, model_file)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ModelLoader().load_from_file(model_file).to(device).eval()

    print("3/4 Распаковка и ИИ-обработка кадров на GPU...")
    subprocess.run(
        ["ffmpeg", "-y", "-i", "input.mp4", "-qscale:v", "1", "-vsync", "0", "work_in/f%08d.png"],
        check=True,
    )

    frames = sorted(glob.glob("work_in/*.png"))
    total = len(frames)

    with torch.no_grad():
        for idx, fpath in enumerate(frames, 1):
            img = cv2.imread(fpath)
            h, w = img.shape[:2]

            tensor = (
                torch.from_numpy(img)
                .permute(2, 0, 1)
                .float()
                .div(255.0)
                .unsqueeze(0)
                .to(device)
            )
            out_tensor = model(tensor)
            out_img = (
                out_tensor.squeeze(0)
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
            cv2.imwrite(out_path, out_img)

            if idx % 100 == 0 or idx == total:
                print(f"Обработано кадров: {idx}/{total}")

    print("4/4 Сборка итогового видео со звуком...")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-r",
            str(fps),
            "-i",
            "work_out/f%08d.png",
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
    print(f"ГОТОВО! Итоговый файл сохранен как: {args.out}")


if __name__ == "__main__":
    main()
