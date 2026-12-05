"""Background Qt workers for downloading and importing models in Model Manager."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

from PySide6.QtCore import QObject, Signal, Slot

from airtestry.backends.imagediffusion.base import capture_tqdm_progress
from airtestry.core.model_catalog import ModelCatalogEntry


class ModelDownloadWorker(QObject):
    """Downloads a Hugging Face model (open or authenticated gated) into its Airtestry models/ folder."""

    status_changed = Signal(str)
    progress_changed = Signal(int, int, str)
    succeeded = Signal(str)  # entry_id
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, entry: ModelCatalogEntry) -> None:
        super().__init__()
        self._entry = entry

    @Slot()
    def run(self) -> None:
        from airtestry.core.cancellation import (
            CANCELLED_SENTINEL,
            GenerationCancelledError,
            cancel_controller,
        )

        with cancel_controller.begin_task(f"Download {self._entry.display_name}"):
            try:
                from huggingface_hub import get_token, hf_hub_download, snapshot_download

                # Maximize parallel Xet chunk download throughput
                os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
                token = get_token()

                self._entry.local_dir.mkdir(parents=True, exist_ok=True)
                self.status_changed.emit(f"Downloading {self._entry.display_name}...")
                self.progress_changed.emit(0, 0, f"Downloading {self._entry.display_name}")

                with capture_tqdm_progress(self.progress_changed.emit):
                    if self._entry.hf_files:
                        total = len(self._entry.hf_files)
                        for idx, filename in enumerate(self._entry.hf_files, start=1):
                            cancel_controller.raise_if_cancelled()
                            self.status_changed.emit(
                                f"Downloading {filename} ({idx}/{total})..."
                            )
                            hf_hub_download(
                                repo_id=self._entry.repo_id,
                                filename=filename,
                                local_dir=str(self._entry.local_dir),
                                token=token,
                            )
                    else:
                        snap_kwargs: dict = {
                            "repo_id": self._entry.repo_id,
                            "local_dir": str(self._entry.local_dir),
                            "token": token,
                        }
                        if self._entry.hf_allow_patterns:
                            snap_kwargs["allow_patterns"] = self._entry.hf_allow_patterns
                        snapshot_download(**snap_kwargs)

                cancel_controller.raise_if_cancelled()
                # Clean up HF CLI metadata cache subfolder if created
                cache_dir = self._entry.local_dir / ".cache"
                if cache_dir.is_dir():
                    shutil.rmtree(cache_dir, ignore_errors=True)

                self.progress_changed.emit(1, 1, "Download complete")
                self.succeeded.emit(self._entry.entry_id)
            except GenerationCancelledError:
                self.error_occurred.emit(CANCELLED_SENTINEL)
            except Exception as exc:  # noqa: BLE001
                err_text = str(exc)
                lower = err_text.lower()
                if self._entry.gated and (
                    "401" in err_text
                    or "403" in err_text
                    or "gated" in lower
                    or "unauthorized" in lower
                    or "access to model" in lower
                ):
                    err_text = (
                        f"Hugging Face denied access to {self._entry.repo_id}.\n\n"
                        "1. Click 'Manual Download ↗' and accept the model license on Hugging Face.\n"
                        "2. Make sure your HF Access Token has Read permission (via 'HF Sign In').\n\n"
                        f"Details: {exc}"
                    )
                self.error_occurred.emit(err_text)
            finally:
                self.finished.emit()


class ModelImportWorker(QObject):
    """Copies manually downloaded model files or folders into the target models/ directory."""

    status_changed = Signal(str)
    progress_changed = Signal(int, int, str)
    succeeded = Signal(str)  # entry_id
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, entry: ModelCatalogEntry, source_paths: list[Path]) -> None:
        super().__init__()
        self._entry = entry
        self._source_paths = source_paths

    @Slot()
    def run(self) -> None:
        from airtestry.core.cancellation import (
            CANCELLED_SENTINEL,
            GenerationCancelledError,
            cancel_controller,
        )

        with cancel_controller.begin_task(f"Import {self._entry.display_name}"):
            try:
                dest_root = self._entry.local_dir
                if self._entry.import_target_subdir:
                    dest_root = dest_root / self._entry.import_target_subdir
                dest_root.mkdir(parents=True, exist_ok=True)

                # Collect (src_file, dst_file) pairs so we can report accurate progress
                copy_pairs: list[tuple[Path, Path]] = []
                for src in self._source_paths:
                    if src.is_file():
                        copy_pairs.append((src, dest_root / src.name))
                    elif src.is_dir():
                        for file_path in src.rglob("*"):
                            if file_path.is_file() and ".cache" not in file_path.parts:
                                rel = file_path.relative_to(src)
                                copy_pairs.append((file_path, dest_root / rel))

                if not copy_pairs:
                    raise ValueError("No files found in the selected import source.")

                total = len(copy_pairs)
                self.status_changed.emit(f"Importing {total} file(s) for {self._entry.display_name}...")
                self.progress_changed.emit(0, total, f"Importing {self._entry.display_name}")

                for idx, (src_file, dst_file) in enumerate(copy_pairs, start=1):
                    cancel_controller.raise_if_cancelled()
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    if src_file.resolve() != dst_file.resolve():
                        shutil.copy2(src_file, dst_file)
                    self.progress_changed.emit(idx, total, f"Copying {src_file.name}")

                self.progress_changed.emit(1, 1, "Import complete")
                self.succeeded.emit(self._entry.entry_id)
            except GenerationCancelledError:
                self.error_occurred.emit(CANCELLED_SENTINEL)
            except Exception as exc:  # noqa: BLE001
                self.error_occurred.emit(str(exc))
            finally:
                self.finished.emit()
