"""Load and clean the Gull & Grind data. Every page and the forecast use these functions."""
from pathlib import Path

import pandas as pd

DATA_FOLDER = Path("data")

# Column name in the file -> the label Jordan sees
MEASURES = {
    "total_sales": "Total sales ($)",
    "customers": "Customers",
    "coffee_sales": "Coffee sales ($)",
    "ice_cream_sales": "Ice-cream sales ($)",
    "food_sales": "Food sales ($)",
}
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SESSION_NAMES = {
    "classes": "Classes", "reading_week": "Reading week", "exams": "Exams",
    "summer_session": "Summer session", "break": "Break",
}


def load_stores():
    return pd.read_csv(DATA_FOLDER / "gull_grind_stores.csv", parse_dates=["opened"])


def add_calendar_columns(table):
    """Add the calendar columns that the charts and the forecast both need."""
    table = table.copy()
    table["month"] = table["date"].dt.month
    table["weekday"] = table["date"].dt.dayofweek  # Monday = 0
    table["week_start"] = table["date"] - pd.to_timedelta(table["weekday"], unit="D")
    table["holiday"] = table["holiday"].fillna("None")
    table["event"] = table["event"].fillna("None")
    return table


def load_sales():
    """Load the sales history. Missing sales stay missing: they are never turned into zeros."""
    sales = pd.read_csv(DATA_FOLDER / "gull_grind_daily_sales.csv", parse_dates=["date"])
    sales = add_calendar_columns(sales)

    # Weather is the same for every store, so fill a missing temperature
    # with the average of the day before and the day after.
    daily_temp = sales.groupby("date")["temp_high_c"].first()
    sales["temp_was_missing"] = sales["temp_high_c"].isna()
    sales["temp_high_c"] = sales["date"].map(daily_temp.interpolate())
    return sales


def load_calendar_2026():
    calendar = pd.read_csv(DATA_FOLDER / "gull_grind_calendar_2026.csv", parse_dates=["date"])
    return add_calendar_columns(calendar)


def open_days(sales):
    """Keep only days with a real sales figure: the store was open and nothing is missing."""
    return sales[(sales["open"] == 1) & sales["total_sales"].notna()]
