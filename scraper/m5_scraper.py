"""
M5 Motorway Crash Scraper (Bristol -> Exeter/Plymouth)
======================================================
Scrapes M5 crash reports from two complementary public sources:

  1. BBC News RSS feeds - four regional feeds covering the M5 corridor:
       - England/Bristol
       - England/Somerset
       - England/Devon
       - England/Gloucestershire
     Each feed returns ~40 recent articles. The scraper filters for M5
     crash/accident/collision mentions, deduplicates by URL, and parses
     the published date.

  2. Google News RSS - searches "M5 crash OR accident OR collision"
     which surfaces articles from multiple outlets (Inrix, Somerset Live,
     Devon Live, Gloucestershire Live, etc.) going back further in time.

Results are deduplicated across both sources, stored in a local SQLite
database (m5_crashes.db) so repeated runs accumulate history without
re-processing the same articles, then visualised as:
  - m5_crashes_per_day.png    : daily bar + 30-day rolling average
  - m5_crashes_per_month.png  : grouped bar by year + overall average

The scraper is polite: 1-2 second random sleep between HTTP requests,
and respects the robots.txt spirit by only using public RSS/news feeds.

Usage
-----
    pip install requests beautifulsoup4 lxml matplotlib pandas tqdm
    python m5_scraper.py

Run regularly (e.g. daily via cron) to accumulate a dataset over time.
Older historical data is limited by what RSS feeds retain (~1-3 months)
but Google News can surface articles from years ago when they remain indexed.
"""

import re
import time
import random
import sqlite3
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DB_PATH   = "m5_crashes.db"
DELAY_MIN = 1.0   # seconds between requests (polite scraping)
DELAY_MAX = 2.5
ROLLING_DAYS = 30
LOOKBACK_YEARS = 2   # only store / chart articles from the past 2 years

# M5 corridor BBC regional RSS feeds
BBC_RSS_FEEDS = [
    ("Bristol/West",       "https://feeds.bbci.co.uk/news/england/bristol/rss.xml"),
    ("Somerset",           "https://feeds.bbci.co.uk/news/england/somerset/rss.xml"),
    ("Devon",              "https://feeds.bbci.co.uk/news/england/devon/rss.xml"),
    ("Gloucestershire",    "https://feeds.bbci.co.uk/news/england/gloucestershire/rss.xml"),
]

# Google News RSS searches (returns up to ~100 results each, sometimes older)
GOOGLE_NEWS_QUERIES = [
    "M5 motorway crash Bristol Exeter",
    "M5 motorway accident Somerset Devon",
    "M5 motorway collision closed",
]

# Keywords in title/description that indicate a crash (not roadworks/flooding)
CRASH_KEYWORDS   = re.compile(
    r"\b(crash|crashed|collision|collided|accident|overturned|overturns|"
    r"road traffic|RTC|smash|pile.?up|struck|hit and run)\b",
    re.IGNORECASE,
)

# Must also mention M5 explicitly
M5_PATTERN = re.compile(r"\bM5\b")

# Exclude items that are clearly not crashes
EXCLUDE_KEYWORDS = re.compile(
    r"\b(roadworks|resurfacing|maintenance|flooding|fog|snow|wind|weather|"
    r"protests?|demonstration|fire(?! involving| truck| engine|works))\b",
    re.IGNORECASE,
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; M5CrashResearch/1.0; "
        "+https://github.com/example/m5-crash-analysis)"
    )
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS crashes (
            url         TEXT PRIMARY KEY,
            title       TEXT,
            published   TEXT,   -- ISO-8601 date string
            source      TEXT,
            description TEXT
        )
    """)
    conn.commit()
    return conn


def insert_crash(conn: sqlite3.Connection, url: str, title: str,
                 published: datetime, source: str, description: str) -> bool:
    """Insert a crash record; return True if it was new. Rejects articles
    older than LOOKBACK_YEARS so the dataset stays within the 2-year window."""
    pub_naive = published.replace(tzinfo=None) if published.tzinfo else published
    cutoff = datetime.now() - pd.DateOffset(years=LOOKBACK_YEARS)
    if pub_naive < cutoff:
        return False   # too old, skip silently

    try:
        conn.execute(
            "INSERT INTO crashes (url, title, published, source, description) "
            "VALUES (?, ?, ?, ?, ?)",
            (url, title, published.isoformat(), source, description or ""),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False   # already exists


def load_all_crashes(conn: sqlite3.Connection) -> pd.DataFrame:
    cutoff = (datetime.now() - pd.DateOffset(years=LOOKBACK_YEARS)).isoformat()
    df = pd.read_sql(
        "SELECT * FROM crashes WHERE published >= ? ORDER BY published",
        conn, params=(cutoff,)
    )
    if df.empty:
        return df
    df["published"] = pd.to_datetime(df["published"], utc=True).dt.tz_convert(None)
    df["date"]  = df["published"].dt.normalize()
    df["year"]  = df["published"].dt.year
    df["month"] = df["published"].dt.month
    return df


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def fetch(url: str) -> str | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        return r.text
    except Exception as e:
        log.warning(f"  Fetch failed for {url}: {e}")
        return None


def polite_sleep():
    time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))


# ---------------------------------------------------------------------------
# Crash detection
# ---------------------------------------------------------------------------

def is_crash(title: str, description: str) -> bool:
    text = f"{title} {description}"
    if not M5_PATTERN.search(text):
        return False
    if not CRASH_KEYWORDS.search(text):
        return False
    # Optional: suppress obvious non-crash items (comment out if too aggressive)
    # if EXCLUDE_KEYWORDS.search(title):
    #     return False
    return True


# ---------------------------------------------------------------------------
# Source 1: BBC RSS feeds
# ---------------------------------------------------------------------------

def parse_rss_date(date_str: str) -> datetime | None:
    """Parse RFC-2822 date from RSS <pubDate>."""
    try:
        return parsedate_to_datetime(date_str)
    except Exception:
        return None


def scrape_bbc_feeds(conn: sqlite3.Connection) -> int:
    added = 0
    for region, url in tqdm(BBC_RSS_FEEDS, desc="BBC RSS feeds"):
        log.info(f"  Fetching BBC {region}: {url}")
        xml_text = fetch(url)
        if not xml_text:
            continue
        polite_sleep()

        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as e:
            log.warning(f"  XML parse error for {url}: {e}")
            continue

        items = root.findall(".//item")
        log.info(f"    {len(items)} items in feed")

        for item in items:
            title       = (item.findtext("title") or "").strip()
            link        = (item.findtext("link")  or "").strip()
            pub_date    = item.findtext("pubDate") or ""
            description = (item.findtext("description") or "").strip()

            if not is_crash(title, description):
                continue

            published = parse_rss_date(pub_date)
            if published is None:
                continue

            new = insert_crash(conn, link, title, published, f"BBC/{region}", description)
            if new:
                added += 1
                log.info(f"    NEW: [{published.date()}] {title[:70]}")

    return added


# ---------------------------------------------------------------------------
# Source 2: Google News RSS
# ---------------------------------------------------------------------------

def scrape_google_news(conn: sqlite3.Connection) -> int:
    added = 0
    base  = "https://news.google.com/rss/search?q={query}&hl=en-GB&gl=GB&ceid=GB:en"

    for query in tqdm(GOOGLE_NEWS_QUERIES, desc="Google News"):
        encoded = requests.utils.quote(query)
        url = base.format(query=encoded)
        log.info(f"  Google News query: '{query}'")
        xml_text = fetch(url)
        if not xml_text:
            continue
        polite_sleep()

        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as e:
            log.warning(f"  XML parse error: {e}")
            continue

        items = root.findall(".//item")
        log.info(f"    {len(items)} results")

        for item in items:
            title       = (item.findtext("title") or "").strip()
            link        = (item.findtext("link")  or "").strip()
            pub_date    = item.findtext("pubDate") or ""
            description = (item.findtext("description") or "").strip()

            # Google News titles often include source: "M5 crash - BBC News"
            # Strip the source suffix for cleaner display
            title_clean = re.sub(r"\s+-\s+\S.*$", "", title).strip()

            if not is_crash(title_clean, description):
                continue

            published = parse_rss_date(pub_date)
            if published is None:
                continue

            new = insert_crash(conn, link, title_clean, published, "GoogleNews", description)
            if new:
                added += 1
                log.info(f"    NEW: [{published.date()}] {title_clean[:70]}")

    return added


# ---------------------------------------------------------------------------
# Charting
# ---------------------------------------------------------------------------

def plot_per_day(df: pd.DataFrame) -> None:
    daily = (
        df.groupby("date").size().rename("crashes")
        .reindex(pd.date_range(df["date"].min(), df["date"].max(), freq="D"), fill_value=0)
    )
    rolling = daily.rolling(ROLLING_DAYS, center=True, min_periods=7).mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(daily.index, daily.values, color="#5b9bd5", alpha=0.5, width=1.0, label="Daily reports")
    ax.plot(daily.index, rolling, color="#c00000", linewidth=2,
            label=f"{ROLLING_DAYS}-day rolling avg")
    ax.set_title(
        "M5 Motorway – Reported Crashes per Day  (Bristol → Exeter, past 2 years)\n"
        "Source: BBC News + Google News RSS scraper",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Crash reports")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig("m5_crashes_per_day.png", dpi=150)
    log.info("Saved: m5_crashes_per_day.png")
    plt.close(fig)


def plot_per_month(df: pd.DataFrame) -> None:
    month_year = df.groupby(["year", "month"]).size().rename("crashes").reset_index()
    years = sorted(month_year["year"].unique())
    months = range(1, 13)
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    n_years   = len(years)
    bar_width = 0.8 / max(n_years, 1)
    x = pd.array(list(months), dtype=float)
    colours = plt.cm.tab10.colors

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    ax1 = axes[0]
    for i, year in enumerate(years):
        sub    = month_year[month_year["year"] == year]
        counts = [int(sub.loc[sub["month"] == m, "crashes"].sum()) for m in months]
        offset = (i - n_years / 2 + 0.5) * bar_width
        ax1.bar(x + offset, counts, width=bar_width, label=str(year),
                color=colours[i % len(colours)], alpha=0.85)
    ax1.set_title("M5 Motorway – Crash Reports by Month and Year  (past 2 years)",
                  fontsize=12, fontweight="bold")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Reports")
    ax1.set_xticks(list(months))
    ax1.set_xticklabels(month_names)
    ax1.legend(title="Year", framealpha=0.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2 = axes[1]
    avg = month_year.groupby("month")["crashes"].mean()
    std = month_year.groupby("month")["crashes"].std().fillna(0)
    ax2.bar(list(months), [avg.get(m, 0) for m in months],
            yerr=[std.get(m, 0) for m in months],
            color="#5b9bd5", alpha=0.8, capsize=4, label="Mean +/- 1 std dev")
    ax2.set_title("M5 Motorway – Average Crash Reports per Calendar Month",
                  fontsize=12, fontweight="bold")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Avg reports per month")
    ax2.set_xticks(list(months))
    ax2.set_xticklabels(month_names)
    ax2.legend(framealpha=0.9)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Note: counts reflect news-reported incidents, not all crashes. "
        "Minor incidents may not be published. Run regularly to accumulate history.",
        fontsize=8, color="grey", y=0.01
    )
    fig.tight_layout()
    fig.savefig("m5_crashes_per_month.png", dpi=150)
    log.info("Saved: m5_crashes_per_month.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log.info("=== M5 Crash Scraper ===")
    conn = init_db(DB_PATH)

    log.info("--- Scraping BBC regional RSS feeds ---")
    bbc_added = scrape_bbc_feeds(conn)

    log.info("--- Scraping Google News RSS ---")
    gnews_added = scrape_google_news(conn)

    total_added = bbc_added + gnews_added
    log.info(f"New records added this run: {total_added}")

    df = load_all_crashes(conn)
    conn.close()

    if df.empty:
        log.warning(
            "No crash data in database yet.\n"
            "RSS feeds only return recent articles (~1-3 months).\n"
            "Run the scraper regularly to accumulate a dataset over time.\n"
            "For immediate historical depth, also check:\n"
            "  - archive.org snapshots of BBC regional travel news\n"
            "  - Inrix historical incident data (commercial, requires account)\n"
            "  - National Highways DATEX II historic feed (requires registration)"
        )
        return

    log.info(f"\nTotal records in DB : {len(df):,}")
    log.info(f"Date range          : {df['date'].min().date()} to {df['date'].max().date()}")
    log.info(f"By year:\n{df.groupby('year').size().to_string()}")
    log.info(f"By source:\n{df.groupby('source').size().to_string()}")

    if len(df) >= 2:
        plot_per_day(df)
        plot_per_month(df)
    else:
        log.info("Not enough data to plot yet — run again after accumulating more articles.")

    log.info("\nDone.")


if __name__ == "__main__":
    main()