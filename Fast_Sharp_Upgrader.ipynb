import json, os

os.makedirs("generated", exist_ok=True)
os.makedirs("temp", exist_ok=True)

notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {"cellView": "form", "id": "fast_cas_upgrader"},
            "outputs": [],
            "source": [
                "#@title ⚡ Быстрый апгрейдер резкости и чистоты (без артефактов на лицах)\n",
                'CATBOX_URL = "https://catbox.moe" #@param {type:"string"}\n',
                'SHARPNESS = 0.45 #@param {type:"slider", min:0.0, max:1.0, step:0.05}\n',
                'DENOISE = 2.0 #@param {type:"slider", min:0.0, max:6.0, step:0.5}\n',
                'CONTRAST = 1.04 #@param {type:"slider", min:0.95, max:1.2, step:0.01}\n',
                'SATURATION = 1.05 #@param {type:"slider", min:0.95, max:1.2, step:0.01}\n',
                'UPSCALE_1080P = True #@param {type:"boolean"}\n',
                'QUALITY_CRF = 17 #@param {type:"slider", min:14, max:22, step:1}\n',
                'AUTO_DOWNLOAD = True #@param {type:"boolean"}\n',
                "\n",
                "import os, subprocess, urllib.request\n",
                "from google.colab import files\n",
                "\n",
                "for f in ['input.mp4', 'clean_video.mp4']:\n",
                "    if os.path.exists(f): os.remove(f)\n",
                "\n",
                "print('1/2 Скачивание видео с Catbox...')\n",
                "req = urllib.request.Request(CATBOX_URL, headers={'User-Agent': 'Mozilla/5.0'})\n",
                "with urllib.request.urlopen(req) as resp, open('input.mp4', 'wb') as out_f:\n",
                "    out_f.write(resp.read())\n",
                "\n",
                "filters = []\n",
                "if DENOISE > 0:\n",
                "    filters.append(f'hqdn3d={DENOISE}:{DENOISE*0.75}:{DENOISE*1.5}:{DENOISE*1.5}')\n",
                "if UPSCALE_1080P:\n",
                "    filters.append('scale=1080:-2:flags=lanczos')\n",
                "if SHARPNESS > 0:\n",
                "    filters.append(f'cas=strength={SHARPNESS}')\n",
                "if CONTRAST != 1.0 or SATURATION != 1.0:\n",
                "    filters.append(f'eq=contrast={CONTRAST}:saturation={SATURATION}')\n",
                "\n",
                "vf_str = ','.join(filters) if filters else 'null'\n",
                "print('2/2 Улучшение четкости и сборка (займет 15-25 сек)...')\n",
                "cmd = [\n",
                "    'ffmpeg', '-y', '-i', 'input.mp4',\n",
                "    '-vf', vf_str,\n",
                "    '-c:v', 'libx264', '-preset', 'slow', '-crf', str(QUALITY_CRF),\n",
                "    '-pix_fmt', 'yuv420p', '-c:a', 'copy', 'clean_video.mp4'\n",
                "]\n",
                "subprocess.run(cmd, check=True)\n",
                "print('✅ ГОТОВО! Файл clean_video.mp4 собран без артефактов.')\n",
                "if AUTO_DOWNLOAD and os.path.exists('clean_video.mp4'):\n",
                "    files.download('clean_video.mp4')\n",
            ],
        }
    ],
}

with open("generated/Fast_Sharp_Upgrader.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)
