# Snapmaker Auto-Painter 

Convert textured or colored 3D models into painted Snapmaker Orca 3MF projects. Designed for the Snapmaker U1.

This can use your existing filament colors to paint the model as close as possible.
Alternatively, it can tell you the ideal filament colors to buy for the model.
Both options leverage color mixing to provide the most accurate painting possible.

These are AI generated scripts with minor human modifications. This project is not affiliated with nor endorsed by Snapmaker.

## Files

Keep these files together in the same folder:

- `AutoPainter_ui.py` — desktop interface
- `AutoPainter.py` — conversion engine
- `requirements_AutoPainter.txt` — Python package dependencies
- `Start_AutoPainter.bat` — optional Windows launcher

## Install

Install Python 3.10 or newer. In PowerShell, change to the folder containing the files and run:

```powershell
python -m pip install -r requirements_AutoPainter.txt
```

Tkinter is included with most standard Windows Python installations. If your Python installation does not include Tkinter, install a Python distribution that includes the Tcl/Tk feature.

## Start the UI

Double-click `Start_AutoPainter.bat`, or run:

```powershell
python AutoPainter_ui.py
```

## Basic workflow

1. Choose an input model. Supported examples include 3MF, GLB/GLTF, OBJ, PLY, and STL. Warning: some models do not properly implement textures and may not import correctly.
2. Choose an output path, or accept the suggested name next to the input model.
3. Optionally select an external texture image. Embedded 3MF textures/materials are detected automatically.
4. Choose **Choose best filaments from my inventory** or **Recommend new colors**.
5. Set the number of physical filaments (1–4), then click **Convert to 3MF**.
6. Open the result in Snapmaker Orca using **File → Open Project**. Check the physical filament order, virtual ColorMix colors, and sliced preview before printing.

## Filament inventory

Click **Manage filaments** to add, edit, or remove spools. Each entry stores:

- A name, such as `Bambu PLA Matte White`
- Brand (optional)
- Material (PLA by default; this is descriptive inventory information)
- HEX color, which can be typed or selected with the color picker

The inventory is saved automatically outside the application folder:

- Windows: `%APPDATA%\SnapmakerAutoPainter\filaments.json`
- macOS/Linux: `~/.config/SnapmakerAutoPainter/filaments.json` (or under `XDG_CONFIG_HOME`)

This means updating or replacing the application files does not erase your saved filament list. The inventory is a regular JSON file and can be backed up. Only the color, name, brand, and material fields are stored; no account or cloud service is involved.

### How “Automatically select from filament inventory” works

The converter reads the stored HEX colors, then greedily selects the requested number of physical spools. At each selection step it evaluates how well the currently selected spools and their available ColorMix combinations represent the model's sampled surface colors. Surface area weights the score, so large visible regions matter more than tiny regions. It uses CIE Lab color distance, matching the converter's final color-mapping method.

This is a heuristic, not a mathematically exhaustive search of every possible spool combination. The selected spools are actual saved colors, not suggested retail products. The converter then maps every triangle to the closest available physical filament or virtual mix.

### “Recommend new colors”

This option ignores the saved inventory and calculates 1–4 target colors from the model. These are target HEX values, not guaranteed matches to commercially available filament.

## Other controls

- **Generate ColorMix combinations:** includes the Snapmaker ColorMix definitions in the output project. Disable it to use physical spools only.
- **Projection:** used only when an external image needs to be projected onto geometry without UV coordinates.
- **Scale:** an additional size multiplier. `1.0` keeps the size recorded by the model; `0.1` makes it one tenth as large.

## Important

- The UI does not change printer profiles or G-code settings. The active Snapmaker U1 printer profile remains responsible for those.
- Use **File → Open Project**, not geometry-only import, so the filament colors and ColorMix settings load.
- Confirm the physical project filament order matches the spools loaded into the U1 toolheads.
- Inspect the sliced preview. ColorMix output is a visual/material approximation; printed appearance depends on the actual filament, opacity, and printer calibration.
