#!/bin/bash

set -e

if [ $# -ne 1 ]; then
    echo "Usage: $0 path/to/config.json"
    exit 1
fi

if [ ! -f "$1" ]; then
    echo "[Error] Config file not found: $1"
    exit 1
fi

CONFIG="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON=""
for candidate in python python3; do
    if "$candidate" -c "import sys; sys.exit(sys.version_info < (3,))" >/dev/null 2>&1; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "[Error] Python 3 was not found."
    exit 1
fi

echo "[Config] $CONFIG"
echo "[Step 1/2] Generating passage surfaces..."
cd "$PROJECT_DIR/Python"
"$PYTHON" -u bladePassageSurfaceGenerator_v2.py --config "$CONFIG"

echo "[Step 2/2] Building OpenFOAM mesh..."
"$PYTHON" -u - "$PROJECT_DIR" "$CONFIG" <<'EOF'
import json
import os
import subprocess
import sys

project_dir, config_path = os.path.abspath(sys.argv[1]), sys.argv[2]
sys.path.insert(0, os.path.join(project_dir, "gui"))
from openfoam_runner import OpenFoamRunner

with open(config_path, encoding="utf-8") as file:
    config = json.load(file)

output_path = os.path.expanduser(str(config.get("outputPath", "../output/")).strip())
output_folder = os.path.abspath(os.path.join(project_dir, "Python", output_path))

runner = OpenFoamRunner(project_dir)
passages = runner.find_generated_passages(output_folder)

if "passage0" not in passages:
    print(f"[Error] No generated passage0 folder found in: {output_folder}")
    sys.exit(1)

if len(passages) == 1:
    command, _ = runner.build_single_passage_command(output_folder, "passage0", strict_exit=True)
elif len(passages) == 2:
    command, _, _ = runner.build_multipassage_command(output_folder, strict_exit=True)
else:
    tolerance_values = {
        "pointMergeTol": config.get("pointMergeTol", 0.7),
        "edgeMergeTol": config.get("edgeMergeTol", 0.00006),
        "integralAdjTol": config.get("integralAdjTol", 0.9),
    }
    try:
        max_cores = int(config.get("maxCores", 0))
    except (TypeError, ValueError):
        max_cores = 0
    if max_cores < 1 or max_cores > (os.cpu_count() or 1):
        max_cores = ""
    command, _, _ = runner.build_full_annulus_command(output_folder, tolerance_values, max_cores, strict_exit=True)

if command is None:
    print("[Error] Could not find bash/WSL or the OpenFOAM mesh build script.")
    sys.exit(1)

print(f"[Passages] {len(passages)} found in {output_folder}")
print(f"[Command] {' '.join(command)}")
sys.exit(subprocess.run(command).returncode)
EOF
