from __future__ import annotations

import argparse
import json

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/generate/stream")
    args = parser.parse_args()

    event = "message"
    with httpx.stream("POST", args.url, json={"prompt": args.prompt}, timeout=120.0) as response:
        if response.is_error:
            response.read()
            raise SystemExit(f"HTTP {response.status_code}: {response.text}")
        for line in response.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = json.loads(line.removeprefix("data:").strip())
                if event == "token":
                    print(data["text"], end="", flush=True)
                elif event == "metrics":
                    print("\n\nMetrics:")
                    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
