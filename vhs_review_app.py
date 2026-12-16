"""Desktop review tool for VHS crop, cadence, and FFmpeg parameters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from path_utils import native_path_text

from vhs_ffmpeg_plan import (
    DISPLAY_ASPECT_PRESETS, analyze_video, audio_summary, build_preview_command,
    cadence_sample_summary, format_cmd_command, format_powershell_command,
    mixed_delivery_treatment, plan_delivery,
)

DISPLAY_ASPECT_OPTIONS = {"Preserve source": None, "Use suggested ratio": "suggested",
                          **DISPLAY_ASPECT_PRESETS}


TREATMENTS = {
    "Use cadence recommendation": "auto",
    "Keep frames as-is": "progressive",
    "Field match · top field first": "fieldmatch_tff",
    "Field match · bottom field first": "fieldmatch_bff",
    "Deinterlace · one frame per field": "deinterlace",
    "Detelecine · verified hard 3:2": "detelecine",
}

EVIDENCE_TREATMENTS = {
    "leave as-is": "progressive",
    "field match (top-first cross pairing)": "fieldmatch_tff",
    "field match (bottom-first cross pairing)": "fieldmatch_bff",
    "deinterlace candidate": "deinterlace",
    "detelecine candidate": "detelecine",
}


def cadence_dropdown_guidance(cadence) -> list[str]:
    """Use the same wording for evidence and the corresponding UI choices."""
    labels = {value: label for label, value in TREATMENTS.items()}
    total = sum(cadence.window_counts.values())
    lines = []
    for evidence, count in cadence.window_counts.items():
        treatment = EVIDENCE_TREATMENTS.get(evidence)
        if treatment:
            qualifier = " (candidate; verify first)" if evidence.endswith("candidate") else ""
            lines.append(f"  {count} of {total} windows support “{labels[treatment]}”{qualifier}.")
        else:
            lines.append(f"  {count} of {total} windows were inconclusive.")
            if detail := cadence.inconclusive_detail():
                lines.append(f"    {detail}.")
    lines.append("")
    delivery = mixed_delivery_treatment(cadence)
    if delivery:
        treatment, warning = delivery
        lines.append(f"Suggested treatment: “{labels[treatment]}”.")
        lines.append(warning)
    elif cadence.kind in labels:
        lines.append(f"“Use cadence recommendation” selects “{labels[cadence.kind]}” for this clip. "
                     f"You can also select “{labels[cadence.kind]}” directly.")
    else:
        lines.append("“Use cadence recommendation” leaves the command pending. "
                     "After reviewing the evidence, select a specific treatment above.")
    return lines


class ReviewApp:
    def __init__(self, root, filename=""):
        self.root = root
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.evidence = self.source = None
        self.command = ""
        self.preview_command = ()
        self.analysis_progress = SimpleQueue()
        root.title("VHS Conversion Review")
        root.geometry("950x690")
        root.minsize(700, 500)
        root.protocol("WM_DELETE_WINDOW", self.close)
        body = ttk.Frame(root, padding=16)
        body.pack(fill="both", expand=True)
        self.path = tk.StringVar(value=native_path_text(filename))
        self.status = tk.StringVar(value="Choose a video to analyze.")
        self.treatment = tk.StringVar(value=next(iter(TREATMENTS)))
        self.mod = tk.StringVar(value="2")
        self.snap_size = tk.BooleanVar()
        self.aspect = tk.StringVar(value="Preserve source")
        self.aspect_hint = tk.StringVar()
        self.cleanup = tk.BooleanVar()
        self.mkv = tk.BooleanVar(value=True)
        self.hevc = tk.BooleanVar(value=True)
        self.cq = tk.StringVar(value="26")
        self.shell = tk.StringVar(value="Command Prompt")

        source_row = ttk.Frame(body)
        source_row.pack(fill="x", pady=(0, 10))
        ttk.Label(source_row, text="Source video").pack(side="left", padx=(0, 8))
        ttk.Entry(source_row, textvariable=self.path).pack(side="left", fill="x", expand=True)
        ttk.Button(source_row, text="Browse…", command=self.browse).pack(side="left", padx=6)
        self.analyze_button = ttk.Button(source_row, text="Analyze", command=self.start)
        self.analyze_button.pack(side="left")
        ttk.Label(body, textvariable=self.status).pack(anchor="w", pady=(0, 8))
        self.progress_bar = ttk.Progressbar(body, mode="indeterminate")

        settings = ttk.Frame(body)
        self.settings = settings
        settings.pack(fill="x", pady=(0, 10))
        ttk.Label(settings, text="Treatment").pack(side="left")
        treatment = ttk.Combobox(settings, textvariable=self.treatment, values=tuple(TREATMENTS),
                                 state="readonly", width=32)
        treatment.pack(side="left", padx=(6, 14))
        ttk.Label(settings, text="Preferred alignment").pack(side="left")
        multiple = ttk.Combobox(settings, textvariable=self.mod, values=("2", "8", "16"),
                                state="readonly", width=4)
        multiple.pack(side="left", padx=6)
        for widget in (treatment, multiple):
            widget.bind("<<ComboboxSelected>>", self.refresh)
        ttk.Checkbutton(settings, text="CUDA cleanup", variable=self.cleanup,
                        command=self.refresh).pack(side="left", padx=8)
        ttk.Checkbutton(settings, text="Snap size", variable=self.snap_size,
                        command=self.refresh).pack(side="left", padx=8)
        aspect_row = ttk.Frame(body)
        aspect_row.pack(fill="x", pady=(0, 10))
        ttk.Label(aspect_row, text="Display aspect").pack(side="left")
        aspect = ttk.Combobox(aspect_row, textvariable=self.aspect, width=21,
                              values=tuple(DISPLAY_ASPECT_OPTIONS), state="readonly")
        aspect.pack(side="left", padx=(6, 12))
        aspect.bind("<<ComboboxSelected>>", self.refresh)
        ttk.Label(aspect_row, textvariable=self.aspect_hint).pack(side="left")

        tabs = ttk.Notebook(body)
        tabs.pack(fill="both", expand=True)
        self.edge_text = self.add_tab(tabs, "Crop & tilt")
        self.cadence_text = self.add_tab(tabs, "Interlacing & telecine")
        self.command_text = self.add_tab(tabs, "FFmpeg command")
        command_controls = ttk.Frame(body)
        command_controls.pack(anchor="e", pady=(8, 0))
        ttk.Checkbutton(command_controls, text="MKV", variable=self.mkv,
                        command=self.refresh).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(command_controls, text="H.265", variable=self.hevc,
                        command=self.change_codec).pack(side="left", padx=(0, 8))
        ttk.Label(command_controls, text="CQ").pack(side="left")
        cq = ttk.Combobox(command_controls, textvariable=self.cq,
                          values=tuple(str(n) for n in range(1, 52)), state="readonly", width=4)
        cq.pack(side="left", padx=(4, 14))
        cq.bind("<<ComboboxSelected>>", self.refresh)
        ttk.Label(command_controls, text="Command shell").pack(side="left")
        shell = ttk.Combobox(command_controls, textvariable=self.shell,
                             values=("Command Prompt", "PowerShell"), state="readonly", width=17)
        shell.pack(side="left", padx=8)
        shell.bind("<<ComboboxSelected>>", self.refresh)
        self.copy_button = ttk.Button(command_controls, text="Copy FFmpeg command",
                                      command=self.copy, state="disabled")
        self.copy_button.pack(side="left")
        self.preview_button = ttk.Button(command_controls, text="Preview in FFplay",
                                        command=self.preview, state="disabled")
        self.preview_button.pack(side="left", padx=(8, 0))

    @staticmethod
    def add_tab(tabs, label):
        panel = ttk.Frame(tabs, padding=8)
        tabs.add(panel, text=label)
        text = ScrolledText(panel, wrap="word", state="disabled", padx=8, pady=8)
        text.pack(fill="both", expand=True)
        return text

    @staticmethod
    def show(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def browse(self):
        path = filedialog.askopenfilename(filetypes=[
            ("Video files", "*.mkv *.mp4 *.avi *.mov *.mpg *.ts"), ("All files", "*")
        ])
        if path:
            self.path.set(native_path_text(path))
            self.start()

    def start(self):
        if str(self.analyze_button["state"]) == "disabled":
            return
        path = Path(self.path.get().strip().strip('"'))
        if not path.is_file():
            self.status.set("Choose an existing video file.")
            return
        self.source, self.evidence = path.absolute(), None
        self.aspect.set("Preserve source")
        self.aspect_hint.set("")
        self.command = ""
        self.copy_button.configure(state="disabled")
        self.preview_command = ()
        self.preview_button.configure(state="disabled")
        for widget in (self.edge_text, self.cadence_text, self.command_text):
            self.show(widget, "")
        self.analyze_button.configure(state="disabled")
        self.status.set(f"Starting analysis · {path.name}")
        self.progress_bar.pack(fill="x", pady=(0, 10), before=self.settings)
        self.progress_bar.start(16)
        self.poll(self.executor.submit(analyze_video, path, progress=self.analysis_progress.put))

    def poll(self, future):
        while True:
            try:
                stage = self.analysis_progress.get_nowait()
            except Empty:
                break
            self.status.set(f"{stage}… · {self.source.name}")
        if not future.done():
            self.root.after(80, self.poll, future)
            return
        self.analyze_button.configure(state="normal")
        self.progress_bar.stop()
        self.progress_bar.pack_forget()
        try:
            self.evidence = future.result()
        except Exception as exc:
            self.status.set(f"Analysis failed: {exc}")
            return
        self.status.set(f"Analyzed {self.source.name}")
        delivery = mixed_delivery_treatment(self.evidence.cadence)
        selected = delivery[0] if delivery else "auto"
        self.treatment.set(next(label for label, value in TREATMENTS.items() if value == selected))
        self.refresh()

    def refresh(self, _event=None):
        if self.evidence is None:
            return
        evidence = self.evidence
        cadence = evidence.cadence
        lines = [str(cadence), cadence_sample_summary(evidence), "", "Window evidence"]
        lines.extend(cadence_dropdown_guidance(cadence))
        inconclusive = cadence.window_counts.get("inconclusive", 0)
        if inconclusive and inconclusive * 2 >= sum(cadence.window_counts.values()):
            lines += ["", "Most windows were inconclusive. Review a moving scene before encoding."]
        lines += ["", "A 3:2-like result calls for review. Use the detelecine override only "
                   "for verified constant-rate hard 3:2 footage."]
        lines += ["", audio_summary(evidence.audio)]
        self.show(self.cadence_text, "\n".join(lines))
        self.command = ""
        self.preview_command = ()
        self.preview_button.configure(state="disabled")
        try:
            plan = plan_delivery(self.source, evidence, dimension_multiple=int(self.mod.get()),
                                 treatment=TREATMENTS[self.treatment.get()], mkv=self.mkv.get(),
                                 hevc=self.hevc.get(), cuda_cleanup=self.cleanup.get(),
                                 snap_size=self.snap_size.get(), cq=int(self.cq.get()),
                                 display_aspect=DISPLAY_ASPECT_OPTIONS[self.aspect.get()])
            summary = plan.crop_report
            self.aspect_hint.set(plan.aspect_suggestion)
            self.preview_command = build_preview_command(plan.command)
            self.preview_button.configure(state="normal" if self.preview_command else "disabled")
            formatter = format_cmd_command if self.shell.get() == "Command Prompt" else format_powershell_command
            try:
                self.command = formatter(plan.command)
                preview_display = formatter(self.preview_command)
            except ValueError as exc:
                self.show(self.edge_text, summary)
                self.show(self.command_text, str(exc))
                self.copy_button.configure(state="disabled")
                return
            command_display = (
                "\n\n".join([f"FFplay preview command\n{preview_display}",
                             f"FFmpeg command\n{self.command}", *plan.explanations]) if self.command else
                f"{cadence}\n\n"
                "Choose a treatment from the dropdown above to generate a command. "
                "The command updates immediately using the existing analysis.\n\n"
                "Choose Keep frames as-is if moving scenes show no combing. "
                "Choose Deinterlace · one frame per field if you’ve verified field-rate motion "
                "and want the same 50p treatment as the customer batch script for a 25 fps input."
            )
        except ValueError as exc:
            summary = f"Crop alignment unavailable: {exc}"
            command_display = str(exc)
        self.show(self.edge_text, summary)
        self.show(self.command_text, command_display)
        self.copy_button.configure(state="normal" if self.command else "disabled")

    def copy(self):
        if self.command:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.command)
            self.status.set(f"{self.shell.get()} command copied.")

    def change_codec(self):
        self.cq.set("26" if self.hevc.get() else "23")
        self.refresh()

    def preview(self):
        if not self.preview_command:
            return
        try:
            player = subprocess.Popen(self.preview_command)
        except FileNotFoundError:
            self.status.set("FFplay was not found on PATH. Install an FFmpeg build that includes it.")
            return
        except OSError as exc:
            self.status.set(f"Could not start FFplay: {exc}")
            return
        self.status.set(f"Playing preview · {self.source.name}")
        self.poll_preview(player)

    def poll_preview(self, player):
        status = player.poll()
        if status is None:
            self.root.after(500, self.poll_preview, player)
        elif status:
            self.status.set(f"FFplay exited with status {status}. Check the terminal for details.")
        else:
            self.status.set("FFplay preview closed.")

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--non-interactive" in argv:
        from vhs_convert import main as convert

        argv.remove("--non-interactive")
        return convert(argv, review_defaults=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--non-interactive", action="store_true",
                        help="Print FFmpeg plans for paths or wildcards without opening the app")
    parser.add_argument("video", nargs="?", default="", help="Prefill the source video path")
    args = parser.parse_args(argv)
    root = tk.Tk()
    ReviewApp(root, args.video)
    root.mainloop()


if __name__ == "__main__":
    raise SystemExit(main())
