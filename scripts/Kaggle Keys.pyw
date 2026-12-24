"""Double-click on the Windows OCR host to manage worker credentials."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kaggle_key import main

if __name__ == "__main__":
    main(Path(r"D:\Services\EvoMind-OCR"))
