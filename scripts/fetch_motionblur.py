"""Download the motion-blur kernel generator of LeviBorodenko/motionblur into gcpt/third_party/motionblur.py.

  python scripts/fetch_motionblur.py

The file is not included in this repository because the upstream repository has no license file.
"""
import urllib.request
from pathlib import Path

COMMIT = "578137887b2067c532bd4e422ff5afdcabfccebf"
URL = f"https://raw.githubusercontent.com/LeviBorodenko/motionblur/{COMMIT}/motionblur.py"
DEST = Path(__file__).resolve().parents[1] / "gcpt" / "third_party" / "motionblur.py"


def main():
    if DEST.exists():
        print(f"{DEST} exists")
        return
    DEST.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
    print(f"wrote {DEST}")


if __name__ == "__main__":
    main()
