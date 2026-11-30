#!/usr/bin/env python3
"""Provenance of Tables 4.2 (RLV) and 4.3 (MA) in Alvin's July 2025 notebooks (his share of 25 Nov 2026).

For every notebook, lists each model block (layers, optimizer, epochs, validation/early stopping/class
weights) and every test result it printed, and marks the results that equal a cell of Table 4.2 or 4.3
(to four decimals). Writes results/E13_alvin_csv/table42_provenance.csv.
  /usr/bin/python3 -I table42_provenance.py <folder with the notebooks>
"""
import csv
import json
import os
import re
import sys

T42 = {(92.11, 90.91): "RLV 9000", (92.05, 97.84): "RLV 12000 on 12000", (93.72, 97.60): "RLV 15000",
       (94.70, 95.53): "RLV 18000", (91.29, 97.29): "RLV 21000 on 9000", (92.82, 97.57): "RLV 24000",
       (88.91, 97.12): "RLV 9000 on 21000", (89.63, 99.48): "RLV 24000 on 9000", (91.32, 94.77): "RLV 9000 on 24000",
       (99.86, 99.36): "MA 9000", (96.86, 99.53): "MA 15000", (94.41, 99.88): "MA 18000", (99.38, 99.90): "MA 21000",
       (87.98, 99.92): "MA 24000", (99.71, 99.86): "MA 24000 on 9000", (99.49, 99.85): "MA 24000 on 15000"}
NOTEBOOKS = ["RLV_9000 2025.ipynb", "RLV_12000_2025.ipynb", "RLV_15000 2025.ipynb", "RLV_18000 2025.ipynb",
             "RLV_21000 2025.ipynb", "RLV_24000 2025.ipynb", "RLV_24000 2025-Detect with 9000 train.ipynb",
             "MIrroring 2025.ipynb"]
RES = re.compile(r"(?:Test_)?TPR = ([0-9.]+) \*\*\* (?:Test_)?TNR = ([0-9.]+)")


def main():
    folder = sys.argv[1]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "E13_alvin_csv",
                       "table42_provenance.csv")
    rows = []
    for nbname in NOTEBOOKS:
        nb = json.load(open(os.path.join(folder, nbname), encoding="utf-8"))
        model, epochs, opt, data = "", "", "", ""
        for i, c in enumerate(nb["cells"]):
            if c.get("cell_type") != "code":
                continue
            src = "".join(c.get("source", []))
            m = re.findall(r'read_csv\("([^"]*)"', src)
            if m:
                data = os.path.basename(m[-1])
            if "Sequential()" in src:
                layers = re.findall(r"layers\.(\w+)\(([^)]*)\)", src)
                model = "-".join(f"{n}{a.split(',')[0].strip('( ')}" for n, a in layers if n in ("Conv2D", "Dense"))
                o = re.findall(r"optimizer\s*=\s*([^,)\n]+)", src)
                opt = o[0].strip() if o else opt
            if ".fit(" in src:
                e = re.findall(r"epochs\s*=\s*(\d+)", src)
                epochs = e[0] if e else epochs
                val = "validation" in src
            for o in c.get("outputs", []):
                t = "".join(o.get("text", [])) if "text" in o else "".join(o.get("data", {}).get("text/plain", []))
                for line in t.splitlines():
                    if "Train_" in line:
                        continue
                    r = RES.search(line)
                    if r:
                        tpr, tnr = float(r.group(1)) * 100, float(r.group(2)) * 100
                        key = (round(tpr, 2), round(tnr, 2))
                        rows.append(dict(notebook=nbname, cell=i, data=data, model=model, optimizer=opt, epochs=epochs,
                                         validation=val, TPR=round(tpr, 2), TNR=round(tnr, 2),
                                         reported_as=T42.get(key, "")))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    found = {r["reported_as"] for r in rows if r["reported_as"]}
    print(f"{len(rows)} test results; table cells found: {len(found)} of {len(T42)}")
    for r in rows:
        print(f"{r['notebook'][:34]:34s} [{r['cell']:>2}] {r['model'][:40]:40s} ep {r['epochs']:>2}  "
              f"{r['TPR']:6.2f}/{r['TNR']:6.2f}  {r['reported_as']}")
    print("missing:", sorted(set(T42.values()) - found))


if __name__ == "__main__":
    main()
