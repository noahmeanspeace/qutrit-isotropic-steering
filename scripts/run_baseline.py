"""Write the native conic solver diagnostics and independent reference."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / ".deps")]
from src.assemblages import mub_effects
from src.finite_sdp import solve_finite


def main():
    from math import sqrt
    data = solve_finite(mub_effects())
    data["analytic"] = (1+3*sqrt(5))/16
    data["error"] = abs(data["analytic"]-data["visibility"])
    text = json.dumps(data, indent=2, allow_nan=False)
    print(text)
    (ROOT/"results"/"mub_baseline.json").write_text(text+"\n",encoding="utf8")


if __name__ == "__main__":
    main()

