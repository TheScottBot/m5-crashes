"""
M5 Motorway Accident Analyser (Bristol to Exeter)
==================================================
Data source: UK Department for Transport STATS19 open data
  https://www.gov.uk/government/statistical-data-sets/road-safety-open-data

STATS19 records every personal-injury road collision reported to the police
in Great Britain. NOTE: by statutory definition, STATS19 only captures
collisions where at least one person was injured (fatal, serious, or slight).
Pure property-damage-only collisions are not recorded nationally in any
publicly available dataset - STATS19 is the most comprehensive proxy available.

Columns relevant to this script (from actual 2023 CSV header):
  first_road_class  - 1=Motorway, 2=A(M), 3=A, 4=B, 5=C, 6=Unclassified
  first_road_number - numeric road number (5 for M5)
  latitude          - WGS84 latitude
  date              - DD/MM/YYYY
  accident_severity - 1=Fatal, 2=Serious, 3=Slight
"""

import os
import sys
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm

DATA_URL = (
    "https://data.dft.gov.uk/road-accidents-safety-data/"
    "dft-road-casualty-statistics-collision-last-5-years.csv"
)
LOCAL_CSV = "dft_collisions_last5years.csv"

LAT_MIN = 50.68   # approx J31 Exeter
LAT_MAX = 51.55   # approx J15/16 Bristol

MOTORWAY_CLASS = 1
M5_ROAD_NUMBER = 5
ROLLING_DAYS   = 30


def download_csv(url, dest):
    print(f"Downloading: {url}")
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest) as bar:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)
                bar.update(len(chunk))
    print("Download complete.\n")


def load_m5_data(csv_path):
    print("Reading CSV...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Total rows: {len(df):,}")
    df.columns = df.columns.str.strip().str.lower()
    print(f"  Columns: {list(df.columns)}\n")

    if "first_road_class" not in df.columns:
        sys.exit("ERROR: 'first_road_class' column not found. See column list above.")

    df["first_road_class"]  = pd.to_numeric(df["first_road_class"],  errors="coerce")
    df["first_road_number"] = pd.to_numeric(df["first_road_number"], errors="coerce")

    m5 = df[
        (df["first_road_class"]  == MOTORWAY_CLASS) &
        (df["first_road_number"] == M5_ROAD_NUMBER)
    ].copy()
    print(f"  M5 rows (class=1, number=5): {len(m5):,}")

    m5["latitude"] = pd.to_numeric(m5["latitude"], errors="coerce")
    m5 = m5[(m5["latitude"] >= LAT_MIN) & (m5["latitude"] <= LAT_MAX)]
    print(f"  Bristol-Exeter corridor:      {len(m5):,}")

    m5["date"]  = pd.to_datetime(m5["date"], dayfirst=True, errors="coerce")
    m5 = m5.dropna(subset=["date"])
    m5["year"]  = m5["date"].dt.year
    m5["month"] = m5["date"].dt.month

    print(f"  Date range: {m5['date'].min().date()} to {m5['date'].max().date()}")
    print(f"  Final rows: {len(m5):,}\n")
    return m5


def plot_accidents_per_day(df):
    daily = (
        df.groupby("date").size().rename("accidents")
        .reindex(pd.date_range(df["date"].min(), df["date"].max(), freq="D"), fill_value=0)
    )
    rolling = daily.rolling(ROLLING_DAYS, center=True).mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(daily.index, daily.values, color="#5b9bd5", alpha=0.45, width=1.0, label="Daily count")
    ax.plot(daily.index, rolling, color="#c00000", linewidth=2.0, label=f"{ROLLING_DAYS}-day rolling avg")
    ax.set_title(
        "M5 Motorway - Personal-Injury Collisions per Day  (J15 Bristol to J31 Exeter)\n"
        "Source: DfT STATS19 open data",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Collisions")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig("m5_accidents_per_day.png", dpi=150)
    print("Saved: m5_accidents_per_day.png")
    plt.close(fig)


def plot_avg_accidents_per_month(df):
    month_year = df.groupby(["year", "month"]).size().rename("accidents").reset_index()
    years = sorted(month_year["year"].unique())
    months = range(1, 13)
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    n_years   = len(years)
    bar_width = 0.8 / n_years
    x = pd.array(list(months), dtype=float)
    colours = plt.cm.tab10.colors

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    ax1 = axes[0]
    for i, year in enumerate(years):
        sub    = month_year[month_year["year"] == year]
        counts = [int(sub.loc[sub["month"] == m, "accidents"].sum()) for m in months]
        offset = (i - n_years / 2 + 0.5) * bar_width
        ax1.bar(x + offset, counts, width=bar_width, label=str(year),
                color=colours[i % len(colours)], alpha=0.85)
    ax1.set_title("M5 Motorway - Collisions by Month and Year  (J15 Bristol to J31 Exeter)",
                  fontsize=12, fontweight="bold")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Collisions")
    ax1.set_xticks(list(months))
    ax1.set_xticklabels(month_names)
    ax1.legend(title="Year", framealpha=0.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2 = axes[1]
    avg = month_year.groupby("month")["accidents"].mean()
    std = month_year.groupby("month")["accidents"].std().fillna(0)
    ax2.bar(list(months), [avg.get(m, 0) for m in months],
            yerr=[std.get(m, 0) for m in months],
            color="#5b9bd5", alpha=0.8, capsize=4, label="Mean +/- 1 std dev")
    ax2.set_title("M5 Motorway - Average Collisions per Calendar Month  (all years combined)",
                  fontsize=12, fontweight="bold")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Avg collisions per month")
    ax2.set_xticks(list(months))
    ax2.set_xticklabels(month_names)
    ax2.legend(framealpha=0.9)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Source: UK DfT STATS19 open data  |  Road: M5  |  Junctions 15-31\n"
        "Note: STATS19 captures only personal-injury collisions reported to police. "
        "Property-damage-only crashes are not recorded in any national UK dataset.",
        fontsize=8, color="grey", y=0.01
    )
    fig.tight_layout()
    fig.savefig("m5_accidents_per_month.png", dpi=150)
    print("Saved: m5_accidents_per_month.png")
    plt.close(fig)


def main():
    if not os.path.exists(LOCAL_CSV):
        download_csv(DATA_URL, LOCAL_CSV)
    else:
        print(f"Using cached file: {LOCAL_CSV}  ({os.path.getsize(LOCAL_CSV)/1e6:.1f} MB)")

    df = load_m5_data(LOCAL_CSV)

    if df.empty:
        sys.exit("No M5 data found after filtering. Check column diagnostic output above.")

    print("=== Summary ===")
    print(f"  Total M5 collisions: {len(df):,}")
    print(f"  By year:\n{df.groupby('year').size().to_string()}")
    if "accident_severity" in df.columns:
        print(f"  Severity (1=Fatal, 2=Serious, 3=Slight):\n{df['accident_severity'].value_counts().sort_index().to_string()}")
    print()

    plot_accidents_per_day(df)
    plot_avg_accidents_per_month(df)
    print("\nDone.")


if __name__ == "__main__":
    main()
