# Tableau Dashboard Guide — Model Monitoring Pipeline

## What you have in the screenshot
Three sheets: **Accuracy Drift**, **Detailed Metrics**, **Daily Volume** — laid out in one dashboard. Good start. Here's how to make it actually impressive.

---

## Sheets to Build (or Fix)

### 1. Accuracy Drift ✓ (exists — improve it)
- Line chart: Date (x) vs Accuracy (y)
- Add a **Reference Line** at 0.78 — label it "Alert Threshold" in red
- Color the line by a calculated field: `IF [Accuracy] < 0.78 THEN "Breach" ELSE "Healthy" END`
- This makes the drift moment visually obvious — line turns red around Day 80

### 2. Detailed Metrics ✓ (exists — simplify it)
- Keep Precision, Recall, ROC-AUC as three separate rows (small multiples)
- Add reference lines for each: Precision 0.70, Recall 0.40, AUC 0.65
- Shared x-axis (Date), same scale 0–1 — makes it easy to compare

### 3. Daily Volume ✓ (exists — it's fine)
- Bar chart, Date vs N Samples
- One colour, keep it simple — it's just context, not the headline

### 4. KPI Scorecard (add this — most interview-ready sheet)
- Use the **latest row** from metrics_log.csv
- Four big number tiles: Accuracy / Precision / Recall / ROC-AUC
- Colour each tile: green if above threshold, red if below
- Add a small delta vs 7-day average underneath each number
- This is what a manager opens first thing — one glance, knows if model is healthy

### 5. Rolling 7-Day Average (add this — shows analytical thinking)
- Calculated field: window average of Accuracy over last 7 rows
- Plot alongside raw Accuracy Drift on the same chart (dashed line)
- Smooths the noise, makes the drift trend cleaner

### 6. Alert Log Table (optional but useful)
- Simple text table: Date | Metric | Value | Threshold
- Pull from alerts.log (or log the same data into a CSV)
- Sorted by date descending — shows the history of breaches

---

## Dashboard Layout

### Dashboard 1 — Operations View (the one you have)
Reorganise the tiles:
```
[ KPI Scorecard — full width, top ]
[ Accuracy Drift + Rolling Avg  |  Detailed Metrics ]
[ Daily Volume — full width, bottom ]
```
Set all date filters to be shared across sheets via a filter action.

### Dashboard 2 — Executive Summary (add this)
Just two things:
- The KPI Scorecard (big, coloured)
- A single sentence auto-generated text box: "Model last checked: [Max Date]. Status: [Healthy / BREACH]"

Designed to be shared with a non-technical stakeholder — zero clutter.

---

## Styling tips that make it look polished
- Use a **dark grey background** (#2D2D2D) with white text — looks cleaner than default white
- Keep fonts consistent: Tableau Book for labels, Tableau Bold for numbers
- Don't use more than two colours: teal for healthy, red for breach
- Turn off gridlines on everything except the metric charts
- Set **Live Connection** on the data source so it auto-updates when monitor.py runs

---

## What to say in an interview
> "The dashboard uses a live CSV connection — every morning after the Python scheduler runs, the Tableau view refreshes automatically with no human action. The KPI scorecard is colour-coded against the same thresholds that fire the Python alerts, so the visual and the automation are always in sync."
