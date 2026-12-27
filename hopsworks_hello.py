"""AgentWeather: Hopsworks hello-world.

Checks that your account, API key and Python client work, by writing 3 dummy rows
to a small feature group and reading them back. Safe to re-run (it upserts).

Setup (PowerShell):
    pip install "hopsworks[python]==5.2.*" python-dotenv   # match the backend version
    # .env must contain:  HOPSWORKS_API_KEY=your_key_here
    python hopsworks_hello.py

The first insert starts a background job, so it can take a minute or two.
"""

import os
import sys

import pandas as pd
from dotenv import load_dotenv

import hopsworks

load_dotenv()
api_key = os.getenv("HOPSWORKS_API_KEY")
if not api_key:
    sys.exit("Add HOPSWORKS_API_KEY to your .env file first.")

project = hopsworks.login(api_key_value=api_key)
print("Logged in to project:", project.name)
fs = project.get_feature_store()

df = pd.DataFrame({
    "city": ["rawalpindi"] * 3,
    "time_utc": pd.to_datetime(["2026-12-20 00:00", "2026-12-20 01:00", "2026-12-20 02:00"]),
    "temp_c": [8.1, 7.6, 7.2],
})

fg = fs.get_or_create_feature_group(
    name="hello_weather",
    version=1,
    description="Hello-world test table for AgentWeather",
    primary_key=["city", "time_utc"],
    event_time="time_utc",
    time_travel_format="HUDI",  # explicit: needs no extra library; supports upserts
)
fg.insert(df, wait=True)  # wait=True blocks until the data is written

print("\nRead back from the feature store:")
print(fg.read())
print("\nIt works. You can delete the 'hello_weather' feature group in the Hopsworks UI.")