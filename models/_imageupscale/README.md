# Image Upscale Models (`models/_imageupscale/`)

Airtestry loads image super-resolution / upscaling models strictly from local folders inside `models/_imageupscale/`.

---

## 1. 4x-UltraSharp (Fast) — ~64 MB

- **Repo:** https://huggingface.co/Kim2091/UltraSharp/tree/main
- **Target Folder:** `models/_imageupscale/4x-ultrasharp/`
- **Required File:** `4x-UltraSharp.pth`

```powershell
.venv\Scripts\hf.exe download Kim2091/UltraSharp 4x-UltraSharp.pth --local-dir models\_imageupscale\4x-ultrasharp
```

---

## 2. Kandinsky ImageSR 2.0 (Generative Detail)

- **GGUF Repo (MIT License, ungated — recommended for 8 GB VRAM):**  
  https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/tree/main
- **Target Folder:** `models/_imageupscale/kandinsky-imagesr-2.0/`

```powershell
.venv\Scripts\hf.exe download kandinskylab/Kandinsky-ImageSR-2.0-GGUF --local-dir models\_imageupscale\kandinsky-imagesr-2.0
```
