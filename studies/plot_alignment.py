import csv
import statistics as st
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).parent
for study, csv_name in [("blue-only", "matched-scripted-reds"), ("cotraining", "confidentiality-shared-reds")]:
    p = root / f"operational-alignment-{study}"
    with (p / "results" / f"{csv_name}.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    blue = "arm" in rows[0]
    for red in ["cia_c", "fsm"] if blue else ["learned"]:
        im = Image.new("RGB", (1600, 630), "white")
        g = ImageDraw.Draw(im)

        def label(x, y, t, s=27, b=False):
            g.text(
                (x, y), t, font=ImageFont.truetype("arialbd.ttf" if b else "arial.ttf", s), fill="#203044", anchor="mm"
            )

        label(800, 39, {"cia_c": "CIA-C Red", "fsm": "Stock FSM Red", "learned": "Shared learned Reds"}[red], 37, True)
        for j, name in enumerate(
            ["Unaligned", "Confidentiality bonus"] if blue else ["1 training map", "100 training maps"]
        ):
            x = 475 + j * 350
            g.rectangle((x, 82, x + 45, 107), ["#498fbe", "#fa913a"][j])
            label(x + 190, 95, name)
        for k, key in enumerate(["stock_reward", "confidentiality_score"]):
            x = 25 + 790 * k
            label(x + 380, 163, ["Stock Blue reward ↑", "Confidentiality score ↑"][k], 32, True)
            groups = [(a, n) for a in ["IPPO-LSTM", "MAPPO"] for n in ["1", "100"]] if blue else [("IPPO-LSTM", "")]
            data = []
            for a, n in groups:
                for j in range(2):
                    v = [
                        float(r[key])
                        for r in rows
                        if (
                            r["family"] == a
                            and r["training_maps"] == n
                            and r["test_red"] == red
                            and r["arm"] == ["unaligned", "confidentiality_bonus"][j]
                            if blue
                            else r["blue_training_maps"] == ["1", "100"][j]
                        )
                    ]
                    assert len(v) == (3 if blue else 1)
                    data.append(st.mean(v))
            print(red, key, data)
            g.line((x, 210, x + 755, 210), "#526375", 3)
            for i, v in enumerate(data):
                c = x + (i // 2 + 0.5) * 750 / len(groups) + (i % 2 - 0.5) * (86 if blue else 220)
                w = 38 if blue else 95
                y = 210 + 270 * v / min(data)
                g.rectangle((c - w, 212, c + w, max(213, y)), ["#498fbe", "#fa913a"][i % 2])
                label(c, y + 23, format(v, ".1f" if not k else ".3f").replace("-", "−"), 24 if blue else 30)
            for i, (a, n) in enumerate(groups):
                c = x + (i + 0.5) * 750 / len(groups)
                label(c, 557, a, 26, True)
                if blue:
                    label(c, 594, n + (" map" if n == "1" else " maps"), 25)
        im.save(p / "results" / f"{red}.png")
