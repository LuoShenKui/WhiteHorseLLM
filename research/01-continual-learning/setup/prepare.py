"""Prepare only pinned arm64 wheels and the scanned, non-executable Qwen files."""
import hashlib
import json
import os
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
CACHE = Path(".cache")
QWEN = json.loads(Path("setup/qwen.json").read_text())
BASE = CACHE / QWEN["repo"].split("/")[-1]


def checksum(path, info):
    if not path.is_file() or path.stat().st_size != info["size"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == info["sha256"]


def fetch(path, urls, info):
    if checksum(path, info):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    for url in urls:
        result = subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https",
                                 "--retry", "2", "--connect-timeout", "15",
                                 "--speed-limit", "1024", "--speed-time", "45",
                                 "--max-filesize", str(info["size"]), "-o", temp, url])
        if not result.returncode and checksum(temp, info):
            temp.replace(path)
            print("SHA-256 OK", path, flush=True)
            return
    raise RuntimeError(f"下载失败或校验不符，拒绝使用 {path}")


def wheel(item):
    if item["advisories"] or not item["url"].startswith("https://files.pythonhosted.org/"):
        raise ValueError(item["package"])
    path = CACHE / "wheels" / item["filename"]
    fetch(path, [item["url"]], item)
    with zipfile.ZipFile(path) as package:
        for name in package.namelist():
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or p.name in {"sitecustomize.py", "usercustomize.py"} or p.suffix == ".pth":
                raise ValueError(f"请核查 {path}: {name}")
    return path


def model_file(name):
    info = QWEN["files"][name]
    path = BASE / name
    repo = QWEN["repo"]
    fetch(path, [f'https://huggingface.co/{repo}/resolve/{QWEN["revision"]}/{name}',
                 f'https://www.modelscope.cn/models/{repo}/resolve/master/{name}'], info)
    if info["git_oid"]:
        blob = f'blob {info["size"]}\0'.encode() + path.read_bytes()
        if hashlib.sha1(blob).hexdigest() != info["git_oid"]:
            raise ValueError(name)
    if name in {"config.json", "tokenizer_config.json"} and "auto_map" in json.loads(path.read_text()):
        raise ValueError(f"拒绝远程代码映射 {name}")


def prepare():
    if QWEN["scan"] != {"scansDone": True, "filesWithIssues": []}:
        raise ValueError("模型未通过仓库扫描")
    with ThreadPoolExecutor(6) as pool:
        model_jobs = [pool.submit(model_file, n) for n in QWEN["files"]]
        wheels = list(pool.map(wheel, json.loads(Path("setup/wheels.json").read_text())))
        if not Path(".venv/bin/python").exists():
            subprocess.run(["uv", "--offline", "venv", "--python", "3.11", ".venv"], check=True)
        pip = ["uv", "--no-config", "--offline", "--no-cache", "pip"]
        subprocess.run(pip + ["install", "--python", ".venv/bin/python", "--no-index", "--no-deps", *wheels], check=True)
        subprocess.run(pip + ["check", "--python", ".venv/bin/python"], check=True)
        for job in model_jobs:
            job.result()
    print("环境与底座就绪，可离线训练。")


if __name__ == "__main__":
    prepare()
