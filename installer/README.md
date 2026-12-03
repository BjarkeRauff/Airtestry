# Building the Offline Windows Installer (`AirtestrySetup.exe`)

Airtestry uses **Inno Setup 6** + a self-contained portable Python runtime so users can install and launch Airtestry on Windows 10/11 without installing Python or pip packages manually.

## Prerequisites

1. A working `.venv` in the project root with all dependencies installed.
2. [Inno Setup 6](https://jrsoftware.org/isdl.php) installed (`ISCC.exe`).

## Build Command

From the project root in PowerShell:

```powershell
.\installer\build_installer.ps1
```

To also bundle the isolated `.venv_trellis2` worker for TRELLIS.2:

```powershell
.\installer\build_installer.ps1 -IncludeTrellis
```

## Output

The compiled offline installer is written to `installer/dist/`:

- `AirtestrySetup.exe` (+ `AirtestrySetup-*.bin` data slices — keep all files in the same folder when distributing)
- Installs per-user to `%LOCALAPPDATA%\Programs\Airtestry` (no admin UAC required, and `models/` + `outputs/` remain writable).
- For 100% air-gapped machines, copy your `models/` folder alongside the installed Airtestry directory.
