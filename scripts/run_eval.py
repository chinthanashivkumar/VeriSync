"""
Script: scripts/run_eval.py
Read-only evaluation runner against data/messages.json.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline import verify_notice

MESSAGES_PATH = PROJECT_ROOT / "data" / "messages.json"


def main() -> None:
    if not MESSAGES_PATH.is_file():
        print("no test messages yet")
        return

    with open(MESSAGES_PATH, mode="r", encoding="utf-8-sig") as f:
        items = json.load(f)

    ok_count = 0
    mismatch_count = 0

    for idx, item in enumerate(items, start=1):
        message = item.get("message", "") if isinstance(item, dict) else ""
        expected = item.get("expected", "") if isinstance(item, dict) else ""

        try:
            result = verify_notice(message)
            got = result.get("verdict", "Unverified") if isinstance(result, dict) else "Unverified"
        except Exception as exc:
            got = f"ERROR ({exc})"

        status = "OK" if got == expected else "MISMATCH"
        if status == "OK":
            ok_count += 1
        else:
            mismatch_count += 1

        print(f"{idx}: expected={expected} got={got} {status}")

    print(f"OK: {ok_count}, MISMATCH: {mismatch_count}")


if __name__ == "__main__":
    main()
