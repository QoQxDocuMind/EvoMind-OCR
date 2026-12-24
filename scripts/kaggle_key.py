"""Local operator controls. No HTTP server, team credential or GPU required."""

import hashlib
import json
import secrets
import tempfile
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path
from time import time

from services.paddle.worker_keys import (
    WorkerKey,
    issue_key,
    list_keys,
    revoke_key,
)


def read_grant(path: Path) -> bytes | None:
    """Read the verifier for display and stale-window detection."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def describe(grant: bytes | None) -> str:
    """Show only the mode and local expiry, never secret material."""
    if grant is None:
        return "No worker key"
    try:
        data = json.loads(grant)
        expiry = datetime.fromtimestamp(data["expires_at"])
        mode = "Reusable" if data.get("reusable") else "Single use"
    except (ValueError, TypeError, KeyError, OSError, OverflowError):
        return "Invalid grant file"
    state = "Expired" if expiry <= datetime.now() else "Expires"
    return f"{mode}   ·   {state} {expiry:%d %b, %H:%M:%S}"


def issue(path: Path, previous: bytes | None, reusable: bool) -> str:
    """Store only the verifier and return the new key once to the operator."""
    token = secrets.token_urlsafe(36)
    issued = int(time())
    grant = {
        "token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
        "issued_at": issued,
        "expires_at": issued + 3600,
    }
    if reusable:
        grant["reusable"] = True
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        pending.write_text(json.dumps(grant), encoding="ascii")
        if read_grant(path) != previous:
            raise OSError("Grant changed")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return token


def revoke(path: Path, previous: bytes) -> None:
    """Revoke only the worker grant that the operator reviewed."""
    if read_grant(path) != previous:
        raise OSError("Grant changed")
    path.unlink()


def worker_rows(directory: Path) -> list[tuple[WorkerKey, str, str, str]]:
    """Combine local key expiry with the last non-sensitive worker heartbeat."""
    now = time()
    snapshot = directory / "kaggle-worker-status.json"
    active = ""
    state = devices = until = "—"
    try:
        data = json.loads(snapshot.read_bytes())
        if 0 <= now - data["heartbeat"] < 45 and now < data["expires_at"]:
            state = str(data["status"]).title()
            devices = str(int(data["gpu_count"]))
            until = datetime.fromtimestamp(data["expires_at"]).strftime("%H:%M:%S")
            active = str(data["worker_id"])
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    rows = []
    for key in list_keys(directory):
        if not key.valid(now):
            rows.append((key, "Expired", "—", "—"))
        elif key.worker_id == active:
            rows.append((key, state, devices, until))
        else:
            rows.append((key, "Offline", "—", "—"))
    return rows


def main(root: Path, copy: Callable[[str], None] | None = None) -> None:
    """Run a host-only window. Opening it never changes the gateway."""
    import tkinter as tk
    from tkinter import messagebox, simpledialog, ttk

    window = tk.Tk()
    window.title("EvoMind · Kaggle workers")
    window.resizable(False, False)
    path = root / "security" / "auth" / "kaggle-session.json"
    tabs = ttk.Notebook(window)
    tabs.pack(padx=16, pady=16)
    workers = ttk.Frame(tabs, padding=18)
    frame = ttk.Frame(tabs, padding=22)
    tabs.add(workers, text="Individual workers")
    tabs.add(frame, text="Legacy session")
    reusable = tk.BooleanVar(value=False)
    status = tk.StringVar()
    notice = tk.StringVar(value="The key is copied once. Send it privately.")
    ttk.Label(frame, text="Kaggle worker key", font=("Segoe UI", 15, "bold")).pack(
        anchor="w"
    )
    ttk.Label(frame, text=str(root)).pack(anchor="w")
    ttk.Label(frame, textvariable=status).pack(anchor="w", pady=14)
    ttk.Checkbutton(
        frame,
        text="Allow reconnects until expiry (upgraded gateway only)",
        variable=reusable,
    ).pack(anchor="w")
    ttk.Label(
        frame,
        text="One hour · One active worker · EVOMIND_KAGGLE_SESSION",
    ).pack(anchor="w", pady=(4, 16))
    actions = ttk.Frame(frame)
    actions.pack(fill="x")
    ttk.Label(frame, textvariable=notice, wraplength=360).pack(anchor="w", pady=(12, 0))

    def clipboard(token: str) -> None:
        window.clipboard_clear()
        window.clipboard_append(token)
        if window.clipboard_get() != token:
            raise tk.TclError("Clipboard unavailable")

    ttk.Label(workers, text="Worker access", font=("Segoe UI", 15, "bold")).pack(
        anchor="w"
    )
    ttk.Label(
        workers, text="90-day keys   ·   1-hour sessions   ·   One active worker"
    ).pack(anchor="w", pady=(3, 12))
    table = ttk.Treeview(
        workers,
        columns=("name", "status", "gpu", "session", "expiry"),
        show="headings",
        selectmode="browse",
        height=8,
    )
    for column, label, width in (
        ("name", "Teammate", 160),
        ("status", "Worker", 90),
        ("gpu", "GPUs", 60),
        ("session", "Session until", 110),
        ("expiry", "Key expires", 145),
    ):
        table.heading(column, text=label)
        table.column(column, width=width, anchor="w")
    table.pack(fill="x")
    controls = ttk.Frame(workers)
    controls.pack(fill="x", pady=12)
    feedback = tk.StringVar(
        value="Generate a key once per operator, then share it privately."
    )
    ttk.Label(workers, textvariable=feedback, wraplength=550).pack(anchor="w")
    ttk.Label(workers, text=f"{root}   ·   Requires the worker-key gateway").pack(
        anchor="w", pady=(5, 0)
    )
    directory = root / "security"
    records: dict[str, WorkerKey] = {}

    def reload_keys() -> None:
        try:
            rows = worker_rows(directory)
        except OSError:
            feedback.set("Cannot read the worker registry.")
            return
        records.clear()
        for key, state, count, until in rows:
            expiry = datetime.fromtimestamp(key.expires_at).strftime("%Y-%m-%d %H:%M")
            values = (key.name, state, count, until, expiry)
            if table.exists(key.worker_id):
                table.item(key.worker_id, values=values)
            else:
                table.insert("", "end", iid=key.worker_id, values=values)
            records[key.worker_id] = key
        for item in table.get_children():
            if item not in records:
                table.delete(item)

    def manage(action: str) -> None:
        selected = table.selection()
        old = records.get(selected[0]) if selected else None
        if action == "Add":
            old = None
            name = simpledialog.askstring("New worker", "Teammate name", parent=window)
            if not name:
                return
        elif not old:
            feedback.set("Select a teammate first.")
            return
        else:
            name = old.name
            if not messagebox.askyesno(
                f"{action} worker key?",
                f"{name} will lose the old key and any running Kaggle job. Continue?",
                parent=window,
                default="no",
            ):
                return
        try:
            if action == "Revoke" and old:
                revoke_key(directory, old)
                feedback.set(f"Revoked access for {name}.")
            else:
                record, token = issue_key(directory, name, old)
                (copy or clipboard)(token)
                feedback.set(
                    f"Copied {record.name}’s key once. Save as EVOMIND_KAGGLE_WORKER_KEY."
                )
        except tk.TclError:
            feedback.set("Key issued, clipboard failed. Select the worker and rotate.")
        except ValueError as exc:
            feedback.set(str(exc))
        except OSError:
            feedback.set("Cannot change the registry. Check permissions and refresh.")
        finally:
            reload_keys()

    for label, action in (
        ("Add & copy", "Add"),
        ("Rotate & copy", "Rotate"),
        ("Revoke", "Revoke"),
    ):
        ttk.Button(controls, text=label, command=partial(manage, action)).pack(
            side="left", padx=(0, 6)
        )
    ttk.Button(controls, text="Refresh", command=reload_keys).pack(side="right")

    def poll() -> None:
        reload_keys()
        window.after(5000, poll)

    poll()

    def refresh() -> None:
        try:
            current = read_grant(path)
            status.set(describe(current))
            generate.configure(state="normal" if path.parent.is_dir() else "disabled")
            remove.configure(state="normal" if current else "disabled")
            if not path.parent.is_dir():
                status.set("Host security folder not found")
        except OSError:
            status.set("Cannot read host security folder")
            generate.configure(state="disabled")
            remove.configure(state="disabled")

    def change(*, delete: bool = False) -> None:
        try:
            previous = read_grant(path)
            if delete and not previous:
                return
            if previous and not messagebox.askyesno(
                "Revoke key?" if delete else "Replace key?",
                describe(previous)
                + "\n\nThis invalidates the current key and can interrupt a Kaggle job. Continue?",
                parent=window,
                default="no",
            ):
                return
            if delete and previous:
                revoke(path, previous)
                notice.set("Key revoked. Local OCR is unchanged.")
            else:
                token = issue(path, previous, reusable.get())
                try:
                    (copy or clipboard)(token)
                except tk.TclError:
                    notice.set("Key issued but not copied. Generate a replacement.")
                else:
                    notice.set("Copied. Paste privately into Kaggle Secrets.")
        except OSError:
            notice.set("Grant changed or could not be updated. Check status and retry.")
        finally:
            refresh()

    generate = ttk.Button(actions, text="Generate & copy", command=change)
    generate.pack(side="left")
    remove = ttk.Button(actions, text="Revoke", command=lambda: change(delete=True))
    remove.pack(side="left", padx=8)
    ttk.Button(actions, text="Refresh", command=refresh).pack(side="right")
    refresh()
    window.mainloop()
