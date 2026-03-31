"""
run_pipeline.py — Scheduler that runs monitor.py every day at 08:00.
Run once with: python run_pipeline.py
The pipeline then fires autonomously every morning.
"""

import schedule
import time
import subprocess
import sys
import os

def job():
    print(f"\n⏰ Running scheduled monitoring job...")
    result = subprocess.run(
        [sys.executable, "monitor.py"],
        capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))
    )
    print(result.stdout)
    if result.returncode != 0:
        print("❌ Error:", result.stderr)

# Schedule daily at 08:00
schedule.every().day.at("08:00").do(job)

print("🚀 Pipeline scheduler started. Will run monitor.py daily at 08:00.")
print("   Press Ctrl+C to stop.\n")

# Also run immediately on startup
job()

while True:
    schedule.run_pending()
    time.sleep(60)
