"""Ten synthetic shop receipts as PNGs, with their true fields (Module 59, section 6). Runs in the course image:
    containers/run.sh python modules/59-workflows/make_receipts.py
Writes runs/59-workflows/receipts/receipt-NN.png and truth.json."""
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path("/course/runs/59-workflows/receipts")
STORES = ["Harbor Hardware", "Green Leaf Grocers", "Copper Kettle Cafe", "Northside Pharmacy", "Pixel & Port",
          "Maple Street Books", "Blue Fin Fish Market", "Summit Outdoor Co", "Lumen Lighting", "Oak & Iron Tools"]
ITEMS = ["AA batteries", "duct tape", "oat milk", "espresso", "notebook", "sunscreen", "HDMI cable", "hand soap",
         "bread loaf", "light bulb", "screwdriver set", "trail mix", "phone case", "tea, green", "olive oil"]


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(59)
    truth = {}
    for n, store in enumerate(STORES):
        items = [(rng.choice(ITEMS), rng.randint(1, 3), round(rng.uniform(0.8, 24.0), 2)) for _ in range(rng.randint(2, 7))]
        sub = round(sum(q * p for _, q, p in items), 2)
        tax = round(sub * 0.08, 2)
        total = round(sub + tax, 2)
        date = f"2026-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}"
        m, d = date[5:7], date[8:]
        shown_date = rng.choice([date, f"{m}/{d}/2026", f"{d}.{m}.2026"])
        lines = [store.upper(), f"{rng.randint(10, 999)} Main St", "", f"Date: {shown_date}   #{rng.randint(1000, 9999)}",
                 "-" * 34]
        for name, q, p in items:
            lines.append(f"{q} x {name:<16}{q * p:>9.2f}")
        lines += ["-" * 34, f"{'Subtotal':<24}{sub:>10.2f}", f"{'Tax 8%':<24}{tax:>10.2f}",
                  f"{'TOTAL':<24}{total:>10.2f}", "", "Thank you!"]
        f = font(22)
        img = Image.new("RGB", (520, 60 + 30 * len(lines)), (250, 248, 240))
        dr = ImageDraw.Draw(img)
        for i, ln in enumerate(lines):
            dr.text((24, 24 + 30 * i), ln, fill=(20, 20, 20), font=f)
        img = img.rotate(rng.uniform(-2.5, 2.5), expand=True, fillcolor=(200, 200, 200))
        name = f"receipt-{n:02d}.png"
        img.save(OUT / name)
        truth[name] = {"store": store, "date": date, "total": total, "n_items": len(items)}
    (OUT / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"wrote {len(truth)} receipts to {OUT}")


if __name__ == "__main__":
    main()
