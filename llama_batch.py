# step5_batch_init.py
import argparse
from pathlib import Path
import subprocess
import csv

def main(crops_dir: str, out_csv: str, model: str, prompt: str, limit: int):
    crops = Path(crops_dir)
    # 只找裁剪图（jpg），需要 png/bmp 的话以后再加
    images = sorted(crops.rglob("*.jpg"))
    print(f"[INFO] 在 {crops} 下找到裁剪图：{len(images)} 张")
        # 打开 CSV，写表头
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(out_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(f)
    writer.writerow(["orig_stem", "crop_path", "model", "prompt", "text"])

    
    for p in images[:limit]:
        cmd = ["ollama", "run", model, str(p), prompt]  # 位置参数：模型名、图片、提示词
        print("[CALL]", " ".join(cmd))
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            print("[ERR]", p, "=>", out.stderr.strip())
            continue
        text = out.stdout.strip()
        print("[OK ]", p.name, "=>", text[:200].replace("\n"," "))  # 打印前200字符，防止一屏太长
        # 计算来源原图名（按你的目录结构：.../<原图名>/crops/<裁剪图>.jpg）
        try:
            orig_stem = p.parent.parent.name  # crops 的上一级文件夹名即原图名
        except Exception:
            orig_stem = ""  # 兜底

        # 规范化文本（去掉换行，避免 CSV 里换行打断）
        text_one_line = " ".join(text.split())

        # 写入 CSV
        writer.writerow([orig_stem, str(p), model, prompt, text_one_line])
        f.close()
        print(f"[INFO] CSV 已写入：{out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    
    ap.add_argument("--crops", required=True, help="裁剪图根目录（会递归搜索 *.jpg）")
    ap.add_argument("--out", required=True, help="将来要写入的 CSV 路径（本步先不写）")
    ap.add_argument("--model", default="llava:7b-v1.5-fp16", help="Ollama 模型名")
    ap.add_argument("--prompt", default="请用一句话客观描述这张裁剪小图。", help="发送给 LLaVA 的提示词")
    ap.add_argument("--limit", type=int, default=3, help="仅先处理前 N 张小图做验证")

    args = ap.parse_args()

    main(args.crops, args.out, args.model, args.prompt, args.limit)
