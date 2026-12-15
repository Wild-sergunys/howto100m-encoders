import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

DATA = Path("data")
VIDEOS = DATA / "videos"

VIDEOS.mkdir(parents=True, exist_ok=True)


def download(row):
    path = VIDEOS / f"{row['video_id']}.mp4"
    size = row["size_bytes"]

    if path.exists() and path.stat().st_size == size:
        return True

    result = subprocess.run(
        [
            "wget",
            "-c",
            "-nv",
            "--tries=3",
            "--timeout=30",
            row["video_url"],
            "-O", str(path),
        ],
        capture_output=True,
        text=True,
    )

    return (
        result.returncode == 0
        and path.exists()
        and path.stat().st_size == size
    )


def main():
    with open(DATA / "selected.jsonl") as f:
        rows = [json.loads(line) for line in f]

    failed = 0

    with ThreadPoolExecutor(max_workers=24) as pool:
        for i, success in enumerate(pool.map(download, rows), 1):
            failed += not success
            print(
                f"[{i}/{len(rows)}] Ошибок: {failed}",
                flush=True,
            )

    print(f"Успешно: {len(rows) - failed}/{len(rows)}")


if __name__ == "__main__":
    main()