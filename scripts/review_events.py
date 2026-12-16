"""Review continuous event intervals without prompts, model scores or sound."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from marvel.event_review import EventReview


def show(review):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("MARVEL   /   Independent event review")
    status, last = tk.StringVar(), tk.StringVar()
    position, timer = review.cursor, None
    height = min(540, max(240, root.winfo_screenheight() - 350))
    ttk.Label(root, text="Watch to a boundary, pause, then label the preceding span.",
              font=("Segoe UI", 13, "bold")).pack(padx=24, pady=(14, 4))
    ttk.Label(root, text="The frame on screen starts the next span. The final frame ends the recording.").pack()
    ttk.Label(root, textvariable=status).pack(pady=6)
    picture = ttk.Label(root)
    picture.pack()
    ttk.Label(root, textvariable=last).pack(pady=6)
    navigation = ttk.Frame(root)
    navigation.pack()
    labels = ttk.Frame(root)
    labels.pack(pady=8)
    ttk.Label(root, text="Negative includes short blinks. Mark unclear boundaries and missing time unscorable.").pack()
    ttk.Label(root, text="Each marked span is saved locally. Close and reopen to resume.").pack(pady=(2, 12))

    def refresh():
        t, path = review.items[position]
        with Image.open(path) as image:
            image.thumbnail((900, height))
            picture.photo = ImageTk.PhotoImage(image)
        picture.configure(image=picture.photo)
        a = review.times[review.cursor]
        status.set(f"Frame {position+1} / {len(review.items)}     |     {a:.3f} to {t:.3f} s"
                   f"     |     Span {t-a:.3f} s     |     {review.identity['split']}")
        previous = review.intervals[-1]["label"] if review.intervals else "none"
        last.set(f"Saved spans   {len(review.intervals)}     |     Last label   {previous}"
                 f"     |     Reviewed through   {a:.3f} s")

    def pause():
        nonlocal timer
        if timer is not None:
            root.after_cancel(timer)
            timer = None
        play.configure(text="Play  (P)")

    def step(delta):
        nonlocal position
        pause()
        position = min(len(review.items)-1, max(review.cursor, position+delta))
        refresh()

    def tick():
        nonlocal timer, position
        timer = None
        if position == len(review.items)-1:
            pause()
            return
        position += 1
        refresh()
        if position == len(review.items)-1:
            pause()
        else:
            schedule()

    def schedule():
        nonlocal timer
        delay = review.times[position+1] - review.times[position]
        timer = root.after(max(1, round(1000 * delay)), tick)

    def toggle():
        if timer is not None:
            pause()
        elif position < len(review.items)-1:
            play.configure(text="Pause  (P)")
            schedule()

    def action(command):
        pause()
        try:
            command()
            refresh()
        except (ValueError, OSError) as error:
            messagebox.showerror("Review incomplete", str(error))

    def export():
        pause()
        try:
            output = review.export()
        except (ValueError, OSError) as error:
            messagebox.showerror("Export blocked", str(error))
            return
        messagebox.showinfo("Review saved", str(output))
        root.destroy()

    play = ttk.Button(navigation, text="Play  (P)", command=toggle)
    play.pack(side="left", padx=4)
    for title, change, key in (("Back", -1, "<Left>"), ("Next", 1, "<Right>")):
        ttk.Button(navigation, text=title, command=lambda d=change: step(d)).pack(side="left", padx=4)
        root.bind(key, lambda event, d=change: step(d))
    ttk.Button(navigation, text="Replay span", command=lambda: step(-position)).pack(side="left", padx=4)
    ttk.Button(navigation, text="Undo span", command=lambda: action(review.undo)).pack(side="left", padx=4)
    ttk.Button(navigation, text="Export", command=export).pack(side="left", padx=4)
    root.bind("p", lambda event: toggle())
    for title, label, key in (("Negative  (N)", "negative", "n"),
            (f"Closure of at least {review.close:g} s  (C)", "closure_event", "c"),
            ("Unscorable  (U)", "unscorable", "u")):
        def mark(event=None, value=label):
            action(lambda: review.mark(position, value))
        ttk.Button(labels, text=title, command=mark).pack(side="left", padx=4)
        root.bind(key, mark)
    refresh()
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reviewer-id", required=True)
    parser.add_argument("--split", required=True, choices=("calibration", "validation", "test"))
    args = parser.parse_args()
    policy = json.loads((ROOT / "configs/phase1.json").read_text(encoding="utf-8"))["policy"]
    show(EventReview(args.frames, args.output, args.reviewer_id, args.split, policy))
