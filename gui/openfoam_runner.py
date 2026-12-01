import os
import shutil
import subprocess

STITCHING_TOLERANCES = {
    "pointMergeTol": ("AG_POINT_MERGE_TOL", 0.7),
    "edgeMergeTol": ("AG_EDGE_MERGE_TOL", 0.00006),
    "nFacesPerSlaveEdge": ("AG_N_FACES_PER_SLAVE_EDGE", 5),
    "edgeFaceEscapeLimit": ("AG_EDGE_FACE_ESCAPE_LIMIT", 10),
    "integralAdjTol": ("AG_INTEGRAL_ADJ_TOL", 0.9),
    "edgeMasterCatchFraction": ("AG_EDGE_MASTER_CATCH_FRACTION", 0.4),
    "edgeCoPlanarTol": ("AG_EDGE_CO_PLANAR_TOL", 0.8),
    "edgeEndCutoffTol": ("AG_EDGE_END_CUTOFF_TOL", 0.0001),
}

#openfoam_runner is a helper between the Windows GUI and openfoam in WSL

class OpenFoamRunner:
    def __init__(self, project_folder):
        self.project_folder = project_folder

    def get_passage_meshes_folder(self):
        return os.path.join(self.project_folder, "passageMeshes")

    def candidate_bash_script_paths(self):
        return [
            os.path.join(self.project_folder, "runtest.sh"),
            os.path.join(self.project_folder, "passageMeshes", "runtest.sh"),
            os.path.join(self.project_folder, "passageMeshes", "multipassagetest.sh"),
        ]

    def find_bash_script(self):
        for candidate in self.candidate_bash_script_paths():
            if os.path.exists(candidate):
                return os.path.abspath(candidate)

        return None

    def find_multipassage_script(self):
        candidate = os.path.join(self.project_folder, "passageMeshes", "multipassagetest.sh")
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
        return None

    def find_full_annulus_script(self):
        candidate = os.path.join(self.project_folder, "passageMeshes", "buildMesh_fullAnnulus.sh")
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
        return None

    def get_bash_working_folder(self, bash_script):
        script_name = os.path.basename(bash_script)

        if script_name == "multipassagetest.sh":
            return os.path.dirname(bash_script)

        return self.project_folder

    def windows_to_wsl_path(self, windows_path): #converts windows path (C:\) into WSL path (/mnt/c/)
        try:
            completed = subprocess.run(
                ["wsl", "wslpath", "-a", windows_path],
                capture_output=True,
                text=True,
                check=True
            )
            return completed.stdout.strip()
        except Exception:
            drive, path_tail = os.path.splitdrive(os.path.abspath(windows_path))
            drive_letter = drive.replace(":", "").lower()
            path_tail = path_tail.replace("\\", "/")
            return f"/mnt/{drive_letter}{path_tail}"

    @staticmethod
    def is_passage_folder_name(folder_name):
        return folder_name.startswith("passage") and folder_name[7:].isdigit()

    @staticmethod
    def passage_sort_key(folder_name):
        try:
            return int(folder_name[7:])
        except ValueError:
            return 0

    def find_generated_passages(self, output_folder): #finds all passages and sorts them
        if not os.path.isdir(output_folder):
            return []

        passages = []
        for folder_name in os.listdir(output_folder):
            folder_path = os.path.join(output_folder, folder_name)
            if os.path.isdir(folder_path) and self.is_passage_folder_name(folder_name):
                passages.append(folder_name)

        return sorted(passages, key=self.passage_sort_key)

    @staticmethod
    def shell_quote(value): #handles spaces in paths
        return "'" + str(value).replace("'", "'\\''") + "'"

    @staticmethod
    def posix_join(*parts): #uses / instead of \ for linux compatability
        cleaned_parts = []

        for index, part in enumerate(parts):
            part = str(part).replace("\\", "/")

            if index == 0:
                cleaned_parts.append(part.rstrip("/"))
            else:
                cleaned_parts.append(part.strip("/"))

        return "/".join(cleaned_parts)

    @staticmethod
    def openfoam_source_command(): #bash command to load openfoam
        return (
            "if [ -f /usr/lib/openfoam/openfoam2412/etc/bashrc ]; then . /usr/lib/openfoam/openfoam2412/etc/bashrc; "
            "elif [ -f /opt/openfoam12/etc/bashrc ]; then . /opt/openfoam12/etc/bashrc; "
            "elif [ -f /usr/lib/openfoam/openfoam12/etc/bashrc ]; then . /usr/lib/openfoam/openfoam12/etc/bashrc; "
            "else true; fi"
        )

    def single_passage_shell_command(self, project_folder, output_folder, passage_name="passage0"):
        passage_meshes_folder = self.posix_join(project_folder, "passageMeshes")

        return " && ".join([
            self.openfoam_source_command(),
            f"cd {self.shell_quote(passage_meshes_folder)}",
            f"rm -rf {self.shell_quote(passage_name)}",
            f"mkdir -p {self.shell_quote(passage_name)}",
            f"cp -r template/* {self.shell_quote(passage_name)}/",
            f"mkdir -p {self.shell_quote(passage_name)}/constant/geometry",
            f"mkdir -p {self.shell_quote(passage_name)}/system",
            f"cp {self.shell_quote(self.posix_join(output_folder, passage_name))}/*.stl {self.shell_quote(passage_name)}/constant/geometry/",
            f"cp {self.shell_quote(self.posix_join(output_folder, passage_name, 'passageParameters'))} {self.shell_quote(passage_name)}/system/",
            f"cd {self.shell_quote(passage_name)}",
            "sed -i 's/\\r$//' system/geomUpdate.sh 2>/dev/null || true",
            "bash ./geomUpdate.sh",
            "blockMesh",
            "checkMesh",
        ])

    def wsl_single_passage_shell_command(self, source_passage_meshes_folder, source_output_folder, passage_name="passage0", strict_exit=False):
        #these are the bash commands for staging, meshing, checking, and saving one passage
        source_passage_meshes_folder = source_passage_meshes_folder.replace("\\", "/")
        source_output_folder = source_output_folder.replace("\\", "/")
        safe_passage_name = str(passage_name).replace("'", "")
        exit_status = '"$CHECKMESH_STATUS"' if strict_exit else "0"

        return rf"""
if ! command -v blockMesh >/dev/null 2>&1; then
    if [ -f "$HOME/.bashrc" ]; then
        . "$HOME/.bashrc" || true
    fi
fi

if ! command -v blockMesh >/dev/null 2>&1; then
    if [ -f /usr/lib/openfoam/openfoam2412/etc/bashrc ]; then
        . /usr/lib/openfoam/openfoam2412/etc/bashrc || true
    elif [ -f /opt/openfoam12/etc/bashrc ]; then
        . /opt/openfoam12/etc/bashrc || true
    elif [ -f /usr/lib/openfoam/openfoam12/etc/bashrc ]; then
        . /usr/lib/openfoam/openfoam12/etc/bashrc || true
    fi
fi

if ! command -v blockMesh >/dev/null 2>&1; then
    echo "[Error] blockMesh was not found after loading OpenFOAM."
    exit 127
fi

set -e

AG_RUN_ROOT="/tmp/AptGridOpenFOAM_aptgrid"
SRC_PASSAGE_MESHES={self.shell_quote(source_passage_meshes_folder)}
SRC_OUTPUT={self.shell_quote(source_output_folder)}
PASSAGE_NAME={self.shell_quote(safe_passage_name)}

rm -rf "$AG_RUN_ROOT"
mkdir -p "$AG_RUN_ROOT/passageMeshes" "$AG_RUN_ROOT/outputData"

cp -a "$SRC_PASSAGE_MESHES/." "$AG_RUN_ROOT/passageMeshes/"
cp -a "$SRC_OUTPUT/." "$AG_RUN_ROOT/outputData/"

cd "$AG_RUN_ROOT/passageMeshes"
echo "[OpenFOAM staging folder] $(pwd)"

find . -name "*.sh" -exec sed -i 's/\r$//' {{}} \;
mkdir -p template/constant/geometry template/system

if [ ! -d "$AG_RUN_ROOT/outputData/$PASSAGE_NAME" ]; then
    echo "[Error] Missing generated folder: $AG_RUN_ROOT/outputData/$PASSAGE_NAME"
    exit 2
fi

if ! ls "$AG_RUN_ROOT/outputData/$PASSAGE_NAME"/*.stl >/dev/null 2>&1; then
    echo "[Error] No STL files found in: $AG_RUN_ROOT/outputData/$PASSAGE_NAME"
    exit 2
fi

if [ ! -f "$AG_RUN_ROOT/outputData/$PASSAGE_NAME/passageParameters" ]; then
    echo "[Error] Missing passageParameters in: $AG_RUN_ROOT/outputData/$PASSAGE_NAME"
    exit 2
fi

rm -rf "$PASSAGE_NAME"
mkdir -p "$PASSAGE_NAME"
cp -a template/. "$PASSAGE_NAME/"
mkdir -p "$PASSAGE_NAME/constant/geometry" "$PASSAGE_NAME/system"
cp "$AG_RUN_ROOT/outputData/$PASSAGE_NAME"/*.stl "$PASSAGE_NAME/constant/geometry/"
cp "$AG_RUN_ROOT/outputData/$PASSAGE_NAME/passageParameters" "$PASSAGE_NAME/system/"

cd "$PASSAGE_NAME"

if [ ! -f ./geomUpdate.sh ]; then
    echo "[Error] Missing geomUpdate.sh in case folder: $(pwd)"
    exit 2
fi

bash ./geomUpdate.sh

unset FOAM_CASE
export FOAM_CASE="$(pwd)"
echo "[OpenFOAM case folder] $(pwd)"

blockMesh
CHECKMESH_STATUS=0
checkMesh || CHECKMESH_STATUS=$?

# Save the finished OpenFOAM mesh back to the original folder,
# matching the original workflow output location:
# APT-Grid/passageMeshes/passage0/constant/polyMesh
DEST_CASE="$SRC_PASSAGE_MESHES/$PASSAGE_NAME"
SRC_CASE="$AG_RUN_ROOT/passageMeshes/$PASSAGE_NAME"
DEST_POLYMESH="$DEST_CASE/constant/polyMesh"
echo "[Saving OpenFOAM mesh] $DEST_POLYMESH"

copy_plain_tree() {{
    SRC_DIR="$1"
    DST_DIR="$2"
    if [ ! -d "$SRC_DIR" ]; then
        return 0
    fi
    rm -rf "$DST_DIR"
    mkdir -p "$DST_DIR"
    (cd "$SRC_DIR" && find . -type d -print) | while IFS= read -r d; do
        mkdir -p "$DST_DIR/$d"
    done
    (cd "$SRC_DIR" && find . -type f -print) | while IFS= read -r f; do
        mkdir -p "$DST_DIR/$(dirname "$f")"
        cat "$SRC_DIR/$f" > "$DST_DIR/$f"
    done
}}

copy_plain_tree "$SRC_CASE/constant/polyMesh" "$DEST_CASE/constant/polyMesh"
copy_plain_tree "$SRC_CASE/constant/geometry" "$DEST_CASE/constant/geometry"
copy_plain_tree "$SRC_CASE/system" "$DEST_CASE/system"
echo "[Saved OpenFOAM mesh] $DEST_POLYMESH"

if [ "$CHECKMESH_STATUS" -ne 0 ]; then
    echo "[Warning] checkMesh returned status $CHECKMESH_STATUS. Mesh files were still saved."
fi
exit {exit_status}
""".strip()

    def wsl_multipassage_shell_command(self, source_passage_meshes_folder, source_output_folder, strict_exit=False):
        # stage everything inside Linux first, then run the existing two-passage script
        source_passage_meshes_folder = source_passage_meshes_folder.replace("\\", "/")
        source_output_folder = source_output_folder.replace("\\", "/")
        exit_status = '"$MESH_STATUS"' if strict_exit else "0"

        return rf"""

if ! command -v blockMesh >/dev/null 2>&1; then
    if [ -f "$HOME/.bashrc" ]; then
        . "$HOME/.bashrc" || true
    fi
fi

if ! command -v blockMesh >/dev/null 2>&1; then
    if [ -f /usr/lib/openfoam/openfoam2412/etc/bashrc ]; then
        . /usr/lib/openfoam/openfoam2412/etc/bashrc || true
    elif [ -f /opt/openfoam12/etc/bashrc ]; then
        . /opt/openfoam12/etc/bashrc || true
    elif [ -f /usr/lib/openfoam/openfoam12/etc/bashrc ]; then
        . /usr/lib/openfoam/openfoam12/etc/bashrc || true
    fi
fi

if ! command -v blockMesh >/dev/null 2>&1; then
    echo "[Error] blockMesh was not found after loading OpenFOAM."
    exit 127
fi

set -e

AG_RUN_ROOT="/tmp/AptGridOpenFOAM_aptgrid"
SRC_PASSAGE_MESHES={self.shell_quote(source_passage_meshes_folder)}
SRC_OUTPUT={self.shell_quote(source_output_folder)}

rm -rf "$AG_RUN_ROOT"
mkdir -p "$AG_RUN_ROOT/passageMeshes" "$AG_RUN_ROOT/outputData"

cp -a "$SRC_PASSAGE_MESHES/." "$AG_RUN_ROOT/passageMeshes/"
cp -a "$SRC_OUTPUT/." "$AG_RUN_ROOT/outputData/"

cd "$AG_RUN_ROOT/passageMeshes"
echo "[OpenFOAM staging folder] $(pwd)"

find . -name "*.sh" -exec sed -i 's/\r$//' {{}} \;
mkdir -p template/constant/geometry template/system

if [ ! -f multipassagetest.sh ]; then
    echo "[Error] Missing multipassagetest.sh in: $(pwd)"
    exit 2
fi

unset FOAM_CASE
MESH_STATUS=0
bash multipassagetest.sh || MESH_STATUS=$?

# Save generated OpenFOAM passage cases back to the original folder
copy_plain_tree() {{
    SRC_DIR="$1"
    DST_DIR="$2"
    if [ ! -d "$SRC_DIR" ]; then
        return 0
    fi
    rm -rf "$DST_DIR"
    mkdir -p "$DST_DIR"
    (cd "$SRC_DIR" && find . -type d -print) | while IFS= read -r d; do
        mkdir -p "$DST_DIR/$d"
    done
    (cd "$SRC_DIR" && find . -type f -print) | while IFS= read -r f; do
        mkdir -p "$DST_DIR/$(dirname "$f")"
        cat "$SRC_DIR/$f" > "$DST_DIR/$f"
    done
}}

for CASE_DIR in passage*; do
    if [ -d "$CASE_DIR" ]; then
        echo "[Saving OpenFOAM case] $SRC_PASSAGE_MESHES/$CASE_DIR"
        SRC_CASE="$AG_RUN_ROOT/passageMeshes/$CASE_DIR"
        DEST_CASE="$SRC_PASSAGE_MESHES/$CASE_DIR"
        mkdir -p "$DEST_CASE/constant"
        # Keep the useful case pieces, but skip OpenFOAM dynamicCode build artifacts.
        copy_plain_tree "$SRC_CASE/constant/polyMesh" "$DEST_CASE/constant/polyMesh"
        copy_plain_tree "$SRC_CASE/constant/geometry" "$DEST_CASE/constant/geometry"
        copy_plain_tree "$SRC_CASE/system" "$DEST_CASE/system"
    fi
done

echo "[Saved OpenFOAM cases] $SRC_PASSAGE_MESHES"
if [ "$MESH_STATUS" -ne 0 ]; then
    echo "[Warning] multipassagetest.sh returned status $MESH_STATUS. Any generated case files were still saved."
fi
exit {exit_status}
""".strip()

    def wsl_full_annulus_shell_command(self, source_passage_meshes_folder, source_output_folder, tolerance_values, max_cores, strict_exit=False):
        source_passage_meshes_folder = source_passage_meshes_folder.replace("\\", "/")
        source_output_folder = source_output_folder.replace("\\", "/")
        exit_status = '"$MESH_STATUS"' if strict_exit else "0"

        return rf"""

if ! command -v blockMesh >/dev/null 2>&1; then
    if [ -f "$HOME/.bashrc" ]; then
        . "$HOME/.bashrc" || true
    fi
fi

if ! command -v blockMesh >/dev/null 2>&1; then
    if [ -f /usr/lib/openfoam/openfoam2412/etc/bashrc ]; then
        . /usr/lib/openfoam/openfoam2412/etc/bashrc || true
    elif [ -f /opt/openfoam12/etc/bashrc ]; then
        . /opt/openfoam12/etc/bashrc || true
    elif [ -f /usr/lib/openfoam/openfoam12/etc/bashrc ]; then
        . /usr/lib/openfoam/openfoam12/etc/bashrc || true
    fi
fi

if ! command -v blockMesh >/dev/null 2>&1; then
    echo "[Error] blockMesh was not found after loading OpenFOAM."
    exit 127
fi

set -e

AG_RUN_ROOT="/tmp/AptGridOpenFOAM_aptgrid"
SRC_PASSAGE_MESHES={self.shell_quote(source_passage_meshes_folder)}
SRC_OUTPUT={self.shell_quote(source_output_folder)}

rm -rf "$AG_RUN_ROOT"
mkdir -p "$AG_RUN_ROOT/passageMeshes" "$AG_RUN_ROOT/outputData"

cp -a "$SRC_PASSAGE_MESHES/." "$AG_RUN_ROOT/passageMeshes/"

for d in "$SRC_OUTPUT"/passage*; do
    if [ -d "$d" ]; then
        cp -a "$d" "$AG_RUN_ROOT/outputData/"
    fi
done

cd "$AG_RUN_ROOT/passageMeshes"
echo "[OpenFOAM staging folder] $(pwd)"

find . -name "*.sh" -exec sed -i 's/\r$//' {{}} \;
mkdir -p template/constant/geometry template/system

cp -a template "$AG_RUN_ROOT/template"

if [ ! -f buildMesh_fullAnnulus.sh ]; then
    echo "[Error] Missing buildMesh_fullAnnulus.sh in: $(pwd)"
    exit 2
fi

unset FOAM_CASE
{self.tolerance_exports(tolerance_values)}
export AG_MAX_CORES={self.shell_quote(max_cores)}
MESH_STATUS=0
bash buildMesh_fullAnnulus.sh || MESH_STATUS=$?

copy_plain_tree() {{
    SRC_DIR="$1"
    DST_DIR="$2"
    if [ ! -d "$SRC_DIR" ]; then
        return 0
    fi
    rm -rf "$DST_DIR"
    mkdir -p "$DST_DIR"
    (cd "$SRC_DIR" && find . -type d -print) | while IFS= read -r d; do
        mkdir -p "$DST_DIR/$d"
    done
    (cd "$SRC_DIR" && find . -type f -print) | while IFS= read -r f; do
        mkdir -p "$DST_DIR/$(dirname "$f")"
        cat "$SRC_DIR/$f" > "$DST_DIR/$f"
    done
}}

cd "$SRC_PASSAGE_MESHES"
{self.remove_old_passage_cases_script()}
rm -rf fullAnnulus
cd "$AG_RUN_ROOT/passageMeshes"

for CASE_DIR in passage* fullAnnulus; do
    if [ -d "$CASE_DIR" ]; then
        echo "[Saving OpenFOAM case] $SRC_PASSAGE_MESHES/$CASE_DIR"
        SRC_CASE="$AG_RUN_ROOT/passageMeshes/$CASE_DIR"
        DEST_CASE="$SRC_PASSAGE_MESHES/$CASE_DIR"
        mkdir -p "$DEST_CASE/constant"
        copy_plain_tree "$SRC_CASE/constant/polyMesh" "$DEST_CASE/constant/polyMesh"
        copy_plain_tree "$SRC_CASE/constant/geometry" "$DEST_CASE/constant/geometry"
        copy_plain_tree "$SRC_CASE/system" "$DEST_CASE/system"
    fi
done

echo "[Saved OpenFOAM cases] $SRC_PASSAGE_MESHES"
if [ "$MESH_STATUS" -ne 0 ]; then
    echo "[Warning] buildMesh_fullAnnulus.sh returned status $MESH_STATUS. Any generated case files were still saved."
fi
exit {exit_status}
""".strip()

    @staticmethod
    def openfoam_setup_script():
        return """
if ! command -v blockMesh >/dev/null 2>&1; then
    if [ -f "$HOME/.bashrc" ]; then
        . "$HOME/.bashrc" || true
    fi
fi

if ! command -v blockMesh >/dev/null 2>&1; then
    if [ -f /usr/lib/openfoam/openfoam2412/etc/bashrc ]; then
        . /usr/lib/openfoam/openfoam2412/etc/bashrc || true
    elif [ -f /opt/openfoam12/etc/bashrc ]; then
        . /opt/openfoam12/etc/bashrc || true
    elif [ -f /usr/lib/openfoam/openfoam12/etc/bashrc ]; then
        . /usr/lib/openfoam/openfoam12/etc/bashrc || true
    fi
fi

if ! command -v blockMesh >/dev/null 2>&1; then
    echo "[Error] blockMesh was not found after loading OpenFOAM."
    exit 127
fi
""".strip()

    def tolerance_exports(self, tolerance_values):
        lines = []
        for key, (env_name, default) in STITCHING_TOLERANCES.items():
            value = tolerance_values.get(key, default)
            if isinstance(default, int):
                value = int(float(value))
            lines.append(f"export {env_name}={self.shell_quote(value)}")
        return "\n".join(lines)

    @staticmethod
    def remove_old_passage_cases_script():
        return """
for CASE_DIR in passage*; do
    case "$CASE_DIR" in
        passage|passage*[!0-9]*) ;;
        *) rm -rf "$CASE_DIR" ;;
    esac
done
""".strip()

    def native_single_passage_shell_command(self, passage_meshes_folder, output_folder, passage_name="passage0", strict_exit=False):
        safe_passage_name = str(passage_name).replace("'", "")
        exit_status = '"$CHECKMESH_STATUS"' if strict_exit else "0"

        return f"""
{self.openfoam_setup_script()}

set -e

PASSAGE_MESHES={self.shell_quote(passage_meshes_folder)}
OUTPUT_DIR={self.shell_quote(output_folder)}
PASSAGE_NAME={self.shell_quote(safe_passage_name)}

cd "$PASSAGE_MESHES"
echo "[OpenFOAM folder] $(pwd)"

if [ ! -d "$OUTPUT_DIR/$PASSAGE_NAME" ]; then
    echo "[Error] Missing generated folder: $OUTPUT_DIR/$PASSAGE_NAME"
    exit 2
fi

if ! ls "$OUTPUT_DIR/$PASSAGE_NAME"/*.stl >/dev/null 2>&1; then
    echo "[Error] No STL files found in: $OUTPUT_DIR/$PASSAGE_NAME"
    exit 2
fi

if [ ! -f "$OUTPUT_DIR/$PASSAGE_NAME/passageParameters" ]; then
    echo "[Error] Missing passageParameters in: $OUTPUT_DIR/$PASSAGE_NAME"
    exit 2
fi

rm -rf "$PASSAGE_NAME"
mkdir -p "$PASSAGE_NAME"
cp -a template/. "$PASSAGE_NAME/"
mkdir -p "$PASSAGE_NAME/constant/geometry" "$PASSAGE_NAME/system"
cp "$OUTPUT_DIR/$PASSAGE_NAME"/*.stl "$PASSAGE_NAME/constant/geometry/"
cp "$OUTPUT_DIR/$PASSAGE_NAME/passageParameters" "$PASSAGE_NAME/system/"

cd "$PASSAGE_NAME"

if [ ! -f ./geomUpdate.sh ]; then
    echo "[Error] Missing geomUpdate.sh in case folder: $(pwd)"
    exit 2
fi

bash ./geomUpdate.sh

export FOAM_CASE="$(pwd)"
echo "[OpenFOAM case folder] $(pwd)"

blockMesh
CHECKMESH_STATUS=0
checkMesh || CHECKMESH_STATUS=$?

if [ "$CHECKMESH_STATUS" -ne 0 ]; then
    echo "[Warning] checkMesh returned status $CHECKMESH_STATUS."
fi
exit {exit_status}
""".strip()

    def native_multipassage_shell_command(self, passage_meshes_folder, output_folder, strict_exit=False):
        exit_status = '"$MESH_STATUS"' if strict_exit else "0"

        return f"""
{self.openfoam_setup_script()}

set -e

cd {self.shell_quote(passage_meshes_folder)}
echo "[OpenFOAM folder] $(pwd)"

if [ ! -f multipassagetest.sh ]; then
    echo "[Error] Missing multipassagetest.sh in: $(pwd)"
    exit 2
fi

mkdir -p template/constant/geometry template/system
{self.remove_old_passage_cases_script()}

unset FOAM_CASE
export AG_OUTPUT_DIR={self.shell_quote(output_folder)}
MESH_STATUS=0
bash multipassagetest.sh || MESH_STATUS=$?

if [ "$MESH_STATUS" -ne 0 ]; then
    echo "[Warning] multipassagetest.sh returned status $MESH_STATUS."
fi
exit {exit_status}
""".strip()

    def native_full_annulus_shell_command(self, passage_meshes_folder, output_folder, tolerance_values, max_cores, strict_exit=False):
        exit_status = '"$MESH_STATUS"' if strict_exit else "0"

        return f"""
{self.openfoam_setup_script()}

set -e

cd {self.shell_quote(passage_meshes_folder)}
echo "[OpenFOAM folder] $(pwd)"

if [ ! -f buildMesh_fullAnnulus.sh ]; then
    echo "[Error] Missing buildMesh_fullAnnulus.sh in: $(pwd)"
    exit 2
fi

mkdir -p template/constant/geometry template/system
{self.remove_old_passage_cases_script()}
rm -rf fullAnnulus

unset FOAM_CASE
export AG_OUTPUT_DIR={self.shell_quote(output_folder)}
export AG_TEMPLATE_DIR="$(pwd)/template"
{self.tolerance_exports(tolerance_values)}
export AG_MAX_CORES={self.shell_quote(max_cores)}
MESH_STATUS=0
bash buildMesh_fullAnnulus.sh || MESH_STATUS=$?

if [ "$MESH_STATUS" -ne 0 ]; then
    echo "[Warning] buildMesh_fullAnnulus.sh returned status $MESH_STATUS."
fi
exit {exit_status}
""".strip()

    def write_shell_script(self, shell_command, script_filename, output_folder):
        """Write a temporary shell script to output_folder and return its local path"""
        os.makedirs(output_folder, exist_ok=True)
        script_path = os.path.join(output_folder, script_filename)

        with open(script_path, "w", encoding="utf-8", newline="\n") as script_file:
            script_file.write("#!/usr/bin/env bash\n")
            script_file.write(shell_command.strip())
            script_file.write("\n")

        try:
            os.chmod(script_path, 0o755)
        except OSError:
            pass

        return script_path

    def write_wsl_shell_script(self, shell_command, script_filename, output_folder):
        """Write a temporary WSL shell script to output_folder and return its WSL path"""
        script_path = self.write_shell_script(shell_command, script_filename, output_folder)
        return self.windows_to_wsl_path(script_path)

    def build_multipassage_command(self, output_folder, strict_exit=False): #builds the final command used to launch the multipssafe workflow on windsows/wsl/linux
        working_folder = self.get_passage_meshes_folder()
        bash_script = self.find_multipassage_script()

        if bash_script is None:
            return None, working_folder, None

        if os.name == "nt":
            if shutil.which("wsl"):
                wsl_passage_meshes_folder = self.windows_to_wsl_path(working_folder)
                wsl_output_folder = self.windows_to_wsl_path(output_folder)
                shell_command = self.wsl_multipassage_shell_command(wsl_passage_meshes_folder, wsl_output_folder, strict_exit)
                wsl_script_path = self.write_wsl_shell_script(shell_command, "aptgrid_openfoam_multipassage.sh", output_folder)
                return ["wsl", "bash", wsl_script_path], working_folder, bash_script

            bash_exe = shutil.which("bash")
            if bash_exe:
                shell_command = self.wsl_multipassage_shell_command(
                    working_folder.replace("\\", "/"),
                    output_folder.replace("\\", "/"),
                    strict_exit
                )
                script_path = self.write_shell_script(shell_command, "aptgrid_openfoam_multipassage.sh", output_folder)
                return [bash_exe, script_path], working_folder, bash_script

            return None, working_folder, bash_script

        # if native linux/macOS path: run OpenFOAM directly with bash, no WSL path conversion
        shell_command = self.native_multipassage_shell_command(working_folder, output_folder, strict_exit)
        script_path = self.write_shell_script(shell_command, "aptgrid_openfoam_multipassage.sh", output_folder)
        return ["bash", script_path], working_folder, bash_script

    def build_full_annulus_command(self, output_folder, tolerance_values, max_cores, strict_exit=False):
        working_folder = self.get_passage_meshes_folder()
        bash_script = self.find_full_annulus_script()

        if bash_script is None:
            return None, working_folder, None

        if os.name == "nt":
            if shutil.which("wsl"):
                wsl_passage_meshes_folder = self.windows_to_wsl_path(working_folder)
                wsl_output_folder = self.windows_to_wsl_path(output_folder)
                shell_command = self.wsl_full_annulus_shell_command(
                    wsl_passage_meshes_folder, wsl_output_folder, tolerance_values, max_cores, strict_exit
                )
                wsl_script_path = self.write_wsl_shell_script(shell_command, "aptgrid_openfoam_full_annulus.sh", output_folder)
                return ["wsl", "bash", wsl_script_path], working_folder, bash_script

            bash_exe = shutil.which("bash")
            if bash_exe:
                shell_command = self.wsl_full_annulus_shell_command(
                    working_folder.replace("\\", "/"),
                    output_folder.replace("\\", "/"),
                    tolerance_values,
                    max_cores,
                    strict_exit
                )
                script_path = self.write_shell_script(shell_command, "aptgrid_openfoam_full_annulus.sh", output_folder)
                return [bash_exe, script_path], working_folder, bash_script

            return None, working_folder, bash_script

        shell_command = self.native_full_annulus_shell_command(
            working_folder, output_folder, tolerance_values, max_cores, strict_exit
        )
        script_path = self.write_shell_script(shell_command, "aptgrid_openfoam_full_annulus.sh", output_folder)
        return ["bash", script_path], working_folder, bash_script

    def build_bash_command(self, bash_script, working_folder):
        if os.name == "nt":
            if shutil.which("wsl"):
                wsl_working_folder = self.windows_to_wsl_path(working_folder)
                wsl_script = self.windows_to_wsl_path(bash_script)
                script_name = os.path.basename(wsl_script)

                if os.path.dirname(bash_script) == working_folder:
                    shell_command = (
                        f'cd "{wsl_working_folder}" || exit 1; '
                        'find . -name "*.sh" -exec sed -i \'s/\\r$//\' {} \\; 2>/dev/null || true; '
                        'mkdir -p template/constant/geometry template/system; '
                        f'bash "{script_name}"'
                    )
                else:
                    shell_command = (
                        f'cd "{wsl_working_folder}" || exit 1; '
                        f'sed -i \'s/\\r$//\' "{wsl_script}" 2>/dev/null || true; '
                        f'bash "{wsl_script}"'
                    )

                return ["wsl", "bash", "-lc", shell_command]

            bash_exe = shutil.which("bash")
            if bash_exe:
                return [bash_exe, bash_script]

            return None

        return ["bash", bash_script]

    def build_single_passage_command(self, output_folder, passage_name="passage0", strict_exit=False): #final command to launch single passage workflow
        working_folder = self.get_passage_meshes_folder()

        if os.name == "nt":
            if shutil.which("wsl"):
                wsl_passage_meshes_folder = self.windows_to_wsl_path(working_folder)
                wsl_output_folder = self.windows_to_wsl_path(output_folder)
                shell_command = self.wsl_single_passage_shell_command(
                    wsl_passage_meshes_folder,
                    wsl_output_folder,
                    passage_name,
                    strict_exit
                )
                wsl_script_path = self.write_wsl_shell_script(shell_command, "aptgrid_openfoam_single.sh", output_folder)
                return ["wsl", "bash", wsl_script_path], working_folder

            bash_exe = shutil.which("bash")
            if bash_exe:
                shell_command = self.wsl_single_passage_shell_command(
                    working_folder.replace("\\", "/"),
                    output_folder.replace("\\", "/"),
                    passage_name,
                    strict_exit
                )
                script_path = self.write_shell_script(shell_command, "aptgrid_openfoam_single.sh", output_folder)
                return [bash_exe, script_path], working_folder

            return None, working_folder

        shell_command = self.native_single_passage_shell_command(
            working_folder, output_folder, passage_name, strict_exit
        )
        script_path = self.write_shell_script(shell_command, "aptgrid_openfoam_single.sh", output_folder)
        return ["bash", script_path], working_folder
