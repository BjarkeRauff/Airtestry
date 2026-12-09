# Airtestry — Maya UniRig Control Rig Script (PySide)

Self-contained Maya Python / PySide script ([unirig_auto_rig.py](unirig_auto_rig.py)) for rigging imported **UniRig** characters (`.fbx` or `.glb`) in Maya 2020–2026 (auto-supports both **PySide6** and **PySide2**).

## Features
- **PySide Tool Window:** Assign required **Geometry** and **Skeleton Root** inputs with one-click `<< Selected` pickers, set **Rig Name**, **Control Scale**, and toggle **IK/FK** limbs.
- **3-Tier Root Hierarchy:** `master_ctrl` → `superRoot_ctrl` → `root_ctrl` with **full uniform scaling** across all three root controls (including IK limbs and pole vectors, with zero double-transforms).
- **Cube Control Shapes:** Every control (`master_ctrl`, `superRoot_ctrl`, `root_ctrl`, FK joints, IK hands/feet, and Pole Vectors) uses clean, auto-scaled 3D cube shapes color-coded by side (Yellow = Center, Cyan = SuperRoot, Orange = Root, Blue = Left, Red = Right).
- **Automatic Limb IK/FK Switching:** Detects `L_Arm`, `R_Arm`, `L_Leg`, and `R_Leg` and exposes `*_IK_FK` (`0 = FK`, `1 = IK`) attributes directly on **`root_ctrl`** with auto visibility switching.
- **Clean Outliner Hierarchy:**
  ```text
  <rig_name>
  ├── ctrl_grp
  ├── ik_systems_grp  (hidden)
  ├── skel_grp        (hidden, inheritsTransform = Off)
  └── geo_grp         (inheritsTransform = Off)
  ```

## Quick Start in Maya
1. Import your UniRig character (`.fbx` or `.glb`) into Maya.
2. Open **Script Editor → Python tab** and run:
   ```python
   import sys
   sys.path.append(r"C:/Users/bjark/_projects/Airtestry/scripts/maya")
   import unirig_auto_rig
   unirig_auto_rig.show_ui()
   ```
3. Pick your **Geometry** and **Skeleton Root** with `<< Selected`, enter a **Rig Name**, and click **Build Control Rig**.
