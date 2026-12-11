#!/usr/bin/env python3
"""ComfyUI-ROCm-Spark 端到端严格 A/B 对照测试脚本（ApplyRocmSparkAttention OFF vs ON）。
逐字复用统一提示词与种子，分别记录端到端耗时、纯采样(DiT)耗时、峰值显存、抽帧与音频，并核查内核页错增量。
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

PROMPT = (
    "阳光洒满的温暖咖啡馆窗边，一位面带微笑的中国年轻女性手捧陶瓷咖啡杯，直视镜头，"
    "用自然清脆的标准普通话说道：“早上好，欢迎光临。” 电影级自然光，35mm 镜头，浅景深，细节极度锐利。"
)


def read_vram_gib(gpu_idx: int) -> float:
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram"], stderr=subprocess.DEVNULL, text=True, timeout=3
        )
        m = re.search(rf"GPU\[{gpu_idx}\]\s*:\s*VRAM Total Used Memory \(B\):\s*(\d+)", out)
        if m:
            return int(m.group(1)) / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def count_page_faults() -> int:
    try:
        out = subprocess.check_output(["dmesg"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        return sum(
            1 for ln in out.splitlines()
            if re.search(r"page fault|GPU reset|ring.*timeout|vm_fault|memory violation", ln, re.I)
        )
    except Exception:
        return -1


class VramMonitor:
    def __init__(self, gpu_idx: int):
        self.gpu_idx = gpu_idx
        self.stop_ev = threading.Event()
        self.peak_vram = 0.0
        self.t = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.t.start()

    def stop(self):
        self.stop_ev.set()
        self.t.join(timeout=2)

    def _loop(self):
        while not self.stop_ev.is_set():
            v = read_vram_gib(self.gpu_idx)
            if v > self.peak_vram:
                self.peak_vram = v
            self.stop_ev.wait(0.35)


def check_queue_empty(url: str) -> bool:
    d = json.loads(urllib.request.urlopen(f"{url}/queue", timeout=10).read())
    return len(d.get("queue_running", [])) + len(d.get("queue_pending", [])) == 0


def run_case(
    url: str,
    gpu_idx: int,
    out_dir: str,
    comfy_out_dir: str,
    ffmpeg_bin: str,
    tag: str,
    model_key: str,
    unet_file: str,
    steps: int,
    w: int,
    h: int,
    frames: int,
    spark_on: bool,
    warmup_steps: int = 1,
    topk: float = 0.20,
    reuse_reblock: bool = True,
) -> dict:
    prefix = f"bench_rocm_spark/{tag}"
    p = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_file, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int4_convrot.safetensors", "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_sol_vae_int8_convrot.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": PROMPT, "width": w, "height": h, "length": frames}},
        "5": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["1", 0], "shift_video": 12.0, "shift_audio": 3.0}},
        "6": {
            "class_type": "ApplyRocmSparkAttention",
            "inputs": {
                "model": ["5", 0],
                "enabled": spark_on,
                "warmup_steps": warmup_steps,
                "topk": topk,
                "min_seq_len": 8192,
                "reuse_reblock": reuse_reblock,
            },
        },
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
        "14": {"class_type": "BasicGuider", "inputs": {"model": ["6", 0], "conditioning": ["10", 0]}},
        "15": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["11", 0], "guider": ["14", 0], "sampler": ["12", 0], "sigmas": ["13", 0], "latent_image": ["10", 1]}},
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["3", 0]}},
        "17": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["15", 0], "vae": ["4", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "audio": ["17", 0], "fps": 24.0, "bit_depth": 8}},
        "19": {"class_type": "SaveVideo", "inputs": {"video": ["18", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
    }
    if model_key == "pika_flex":
        p["12"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "lcm"}}
        p["13"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.99, 0.96, 0.87, 0.65, 0.35, 0.0"}}
    else:
        p["12"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}
        p["13"] = {"class_type": "BasicScheduler", "inputs": {"model": ["6", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}}

    pf0 = count_page_faults()
    mon = VramMonitor(gpu_idx)
    mon.start()
    t0 = time.time()
    res = {
        "tag": tag,
        "model": model_key,
        "w": w,
        "h": h,
        "frames": frames,
        "spark_on": spark_on,
        "status": "fail",
        "wall_s": 0.0,
        "peak_vram_gib": 0.0,
        "pf_delta": 0,
        "err": "",
    }
    try:
        req = urllib.request.Request(
            f"{url}/prompt",
            data=json.dumps({"prompt": p}).encode(),
            headers={"Content-Type": "application/json"},
        )
        resp = json.loads(urllib.request.urlopen(req, timeout=30).read())
        pid = resp["prompt_id"]
        while True:
            time.sleep(1.5)
            if time.time() - t0 > 900:
                res["err"] = "timeout_900s"
                break
            hist = json.loads(urllib.request.urlopen(f"{url}/history/{pid}", timeout=15).read())
            if pid in hist:
                st = hist[pid].get("status", {})
                res["wall_s"] = round(time.time() - t0, 2)
                if st.get("status_str") == "success":
                    res["status"] = "ok"
                    # 提取执行时间戳（如有 execution_start / execution_success）
                    msgs = st.get("messages", [])
                    t_start = t_end = None
                    for m in msgs:
                        if m[0] == "execution_start":
                            t_start = m[1].get("timestamp")
                        elif m[0] == "execution_success":
                            t_end = m[1].get("timestamp")
                    if t_start and t_end:
                        res["exec_s"] = round((t_end - t_start) / 1000.0, 2)
                    outs = hist[pid].get("outputs", {}).get("19", {})
                    imgs = outs.get("images") or outs.get("videos") or []
                    if imgs:
                        sub = imgs[0].get("subfolder", "")
                        fn = imgs[0].get("filename", "")
                        mp4 = os.path.join(comfy_out_dir, sub, fn)
                        if os.path.exists(mp4):
                            res["mp4"] = mp4
                            if os.path.isfile(ffmpeg_bin) or shutil.which(ffmpeg_bin):
                                png = os.path.join(out_dir, f"{tag}_f24.png")
                                wav = os.path.join(out_dir, f"{tag}.wav")
                                subprocess.run(
                                    [ffmpeg_bin, "-y", "-v", "error", "-i", mp4,
                                     "-vf", f"select=eq(n\\,{min(24, frames - 1)})", "-frames:v", "1", png],
                                    check=False,
                                )
                                subprocess.run(
                                    [ffmpeg_bin, "-y", "-v", "error", "-i", mp4,
                                     "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav],
                                    check=False,
                                )
                                res["png"] = png
                                res["wav"] = wav
                else:
                    for m in st.get("messages", []):
                        if m[0] == "execution_error":
                            res["err"] = str(m[1].get("exception_message", ""))[:300]
                break
    except Exception as e:
        res["wall_s"] = round(time.time() - t0, 2)
        res["err"] = str(e)[:300]
    finally:
        mon.stop()
        res["peak_vram_gib"] = round(mon.peak_vram, 2)
        pf1 = count_page_faults()
        res["pf_delta"] = (pf1 - pf0) if (pf0 >= 0 and pf1 >= 0) else -1
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description="ComfyUI-ROCm-Spark 端到端 A/B 对照基准脚本")
    ap.add_argument("--url", default="http://127.0.0.1:8188", help="ComfyUI 服务地址")
    ap.add_argument("--gpu-idx", type=int, default=0, help="用于监控显存占用的 GPU 序号")
    ap.add_argument("--label", "--node", dest="label", default="rocm", help="测试标签名（用于输出文件前缀）")
    ap.add_argument("--out-dir", default="./bench_out", help="A/B 汇总报告与抽帧输出目录")
    ap.add_argument("--comfy-out-dir", required=True, help="ComfyUI 的 output 目录路径")
    ap.add_argument("--unet-fused", default="minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors", help="4 步蒸馏主模型文件名")
    ap.add_argument("--unet-pika", default="minimax_h3_fl2va_pika_flex_v1_int8_convrot.safetensors", help="6 步可选对照模型文件名（留空跳过）")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg 可执行文件路径")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not check_queue_empty(args.url):
        print(f"ERROR: {args.label} 队列非空，已中止以免与当前任务争抢显存", file=sys.stderr)
        sys.exit(2)

    print(f"=== Starting ComfyUI-ROCm-Spark A/B [{args.label}] (prompt_len={len(PROMPT)}, repr={PROMPT!r}) ===", flush=True)

    fused = args.unet_fused
    pika = args.unet_pika

    # 1. 热身（加载 CLIP + DiT + VAE 到缓存，消除后续 A/B 的首次加载偏差）
    run_case(args.url, args.gpu_idx, args.out_dir, args.comfy_out_dir, args.ffmpeg,
             f"{args.label}_warmup_720p", "fused", fused, 4, 1280, 736, 25, spark_on=False)

    cases = [
        (f"{args.label}_fused_1080P_OFF", "fused", fused, 4, 1920, 1088, 49, False),
        (f"{args.label}_fused_1080P_ON",  "fused", fused, 4, 1920, 1088, 49, True),
        (f"{args.label}_fused_2K_OFF",    "fused", fused, 4, 2560, 1440, 49, False),
        (f"{args.label}_fused_2K_ON",     "fused", fused, 4, 2560, 1440, 49, True),
    ]
    if pika:
        cases.extend([
            (f"{args.label}_pika_warmup",     "pika_flex", pika, 6, 1280, 736, 25, False),
            (f"{args.label}_pika_1080P_OFF",  "pika_flex", pika, 6, 1920, 1088, 49, False),
            (f"{args.label}_pika_1080P_ON",   "pika_flex", pika, 6, 1920, 1088, 49, True),
        ])

    results = []
    for tag, mk, uf, st, w, h, fr, on in cases:
        r = run_case(args.url, args.gpu_idx, args.out_dir, args.comfy_out_dir, args.ffmpeg,
                     tag, mk, uf, st, w, h, fr, spark_on=on)
        results.append(r)
        if r["status"] != "ok":
            print(f"CASE FAILED: {tag}: {r['err']}", flush=True)

    with open(os.path.join(args.out_dir, f"ab_results_{args.label}.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"=== DONE {args.label} ===", flush=True)


if __name__ == "__main__":
    main()
