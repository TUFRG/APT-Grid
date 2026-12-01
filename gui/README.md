# APT-Grid GUI

A desktop interface for APT-Grid. It lets you pick the input curve files, set the mesh parameters, generate the passage surfaces and build the OpenFOAM mesh without editing the Python scripts by hand.

## Requirements

- Python 3 with the packages in `requirements.txt`. From the project folder, run:
  ```
  pip install -r requirements.txt
  ```
- tkinter, which the GUI is built with. It is included with Python on Windows. On Linux, install the `python3-tk` system package.
- OpenFOAM from openfoam.com (for example v2412), needed only for building the mesh. The openfoam.org versions, such as OpenFOAM 12, do not work because the mesh setup uses `#eval`.
  - On Windows, install WSL with OpenFOAM inside it. The GUI runs the mesh build in WSL automatically.
  - On Linux, install OpenFOAM normally.

## Starting the GUI

From the project folder:

```
python gui/main.py
```

## Pages

| Page | What it is for |
|---|---|
| Home | Start screen. Click **Start New Project** to begin. |
| Files | The input data folder, the hub, casing and blade curve files, and the output folder. See `inputData/README_fileFormatting.txt` for the curve file format. |
| Basic Setup | Number of blades, periodic or aperiodic, scale, and radial points. |
| Boundary Layer | Reference flow values and y⁺ targets. The GUI can calculate the boundary-layer thickness and first cell size from these, or you can enter them yourself. |
| Mesh Tuning | Grading ratios, extra tangential and axial refinement, and leading/trailing-edge clustering. |
| Advanced | Blade cut and arclength controls, angle constraints, and the stitching tolerances used to join a full-annulus mesh. |
| Run | Run settings, the run buttons, and the console output. |

Each setting has a **?** icon that explains what it does. **Clear All** resets the settings on that page to their defaults.

## Running

1. Fill in the **Files** page and adjust the settings on the other pages as needed.
2. On the **Run** page, choose:
   - **Write STL files**: keep this on if you will build the OpenFOAM mesh, since the mesh build uses the STL files. Turn it off only when the output folder already has STL files from a run with the same geometry and boundary-layer sizes.
   - **CPU cores**: how many passages are processed at the same time. Lower it to keep the computer responsive.
3. Click **Generate Surfaces**. This saves the settings as `apt_grid_run_config.json` in the output folder, then creates one `passage` folder per passage in the output folder.
4. Click **Build OpenFOAM Mesh**. The GUI picks the workflow based on how many passage folders it finds:
   - 1 passage (periodic): builds and checks a single-passage mesh.
   - 2 passages: builds the two-passage test mesh.
   - 3 or more passages (aperiodic full wheel): builds every passage mesh in parallel, then merges and stitches them into one full ring using the stitching tolerances from the **Advanced** page. Empty patches left over from stitching are removed at the end.

   The finished meshes are saved in `passageMeshes`. For a full wheel, the joined ring is in `passageMeshes/fullAnnulus`, and the individual passage meshes are in `passageMeshes/passage*`.

Progress and errors are shown in the console on the **Run** page.

## Running without the GUI

To run on another machine, such as a cluster, without the GUI:

1. Set everything up in the GUI and click **Export Config File** on the **Run** page. This saves the settings as a JSON file without running anything.
2. Copy the JSON file to the other machine and open it in a text editor. Update `dataPath` and `outputPath` to folders on that machine, and change any other values you want. A `maxCores` of `0` means use all cores.
3. From the project folder, run the line below. The JSON file can be in any folder.
   ```
   ./no_gui.sh path/to/config.json
   ```
   This generates the passage surfaces and then builds the OpenFOAM mesh, the same as the two buttons in the GUI. It exits with an error code if any step fails.

## Icon credits

The GUI icons are from the Noun Project and are used under the [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) license.

- Mesh by Tim R from Noun Project (CC BY 3.0)
- Home by novani from Noun Project (CC BY 3.0)
- Folder by Alzam from Noun Project (CC BY 3.0)
- grid by Studio Danro from Noun Project (CC BY 3.0)
- layer by Nurfajri Aldi from Noun Project (CC BY 3.0)
- tune by Dewi Tresnasih from Noun Project (CC BY 3.0)
- setting by Apriliza from Noun Project (CC BY 3.0)
- play button by Max Ten from Noun Project (CC BY 3.0)
- Info by SM Rony from Noun Project (CC BY 3.0)
