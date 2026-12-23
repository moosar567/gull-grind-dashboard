"""The 2026 forecast: one regression per store on open days.

What each regression explains is log(sales at constant prices), using weekday, month,
holiday, festival, Brock session, promotion, temperature, rain, snow and yearly growth.
The log means effects are percentages: "a rainy day is x% lower", not "$x lower".
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Port Dalhousie never opens in winter and Brock closes on holidays, so some effects never
# occur for them. statsmodels handles that but warns about it each time.
warnings.filterwarnings("ignore", message=".*rank-deficient.*")

# Menu price increases. The first four are estimates from sales per customer, which
# jumps at these dates in every store. The 2026 increase was announced by management.
PRICE_INCREASES = {
    "2022-06-01": 0.05,
    "2023-03-01": 0.05,
    "2024-04-01": 0.04,
    "2025-05-01": 0.03,
    "2026-04-01": 0.03,
}
TRAINING_START = "2022-04-01"      # January to March 2022 was unusually weak in every store
DOWNTOWN_DROP = "2024-09-18"       # Downtown's sales fell suddenly here and stayed lower
FALLS_OPENING = "2024-05-17"
FALLS_RAMP_DAYS = 150              # Niagara Falls took about five months to find its level
SUMMER_MONTHS = [6, 7, 8]

EFFECTS = ("C(weekday) + C(month) + C(holiday) + C(event) + C(brock_session)"
           " + promo + temp + heat + rain + snow")


def price_level(dates):
    """Menu prices relative to the start of 2022 (1.00)."""
    level = np.ones(len(dates))
    for start, increase in PRICE_INCREASES.items():
        level = level * np.where(dates >= pd.Timestamp(start), 1 + increase, 1.0)
    return level


def typical_weather(sales):
    """Average high for each day of the year (15-day average) and share of rain/snow days by month."""
    weather = sales.drop_duplicates("date")
    by_day = weather.groupby(weather["date"].dt.dayofyear)["temp_high_c"].mean()
    by_day = by_day.reindex(range(1, 367)).interpolate()
    # Repeat the year so the 15-day average also works in early January and late December
    three_years = pd.concat([by_day, by_day, by_day])
    smooth = three_years.rolling(15, center=True).mean().iloc[366:732]
    rain = (weather["weather"] == "rain").groupby(weather["month"]).mean()
    snow = (weather["weather"] == "snow").groupby(weather["month"]).mean()
    return smooth, rain, snow


def add_typical_weather(calendar, sales, summer_warmer=0.0, summer_rain_change=0.0):
    """Give each future day typical weather, plus any summer 'what if' the user chose."""
    temperature, rain, snow = typical_weather(sales)
    calendar = calendar.copy()
    summer = calendar["month"].isin(SUMMER_MONTHS)
    calendar["temp"] = calendar["date"].dt.dayofyear.map(temperature) + summer * summer_warmer
    rain_share = calendar["month"].map(rain) + summer * summer_rain_change
    calendar["rain"] = rain_share.clip(0, 1)
    calendar["snow"] = calendar["month"].map(snow).fillna(0)
    return calendar


def add_model_columns(table):
    table = table.copy()
    table["heat"] = table["temp"].clip(lower=18)  # lets warm days matter more than cool ones
    table["years"] = (table["date"] - pd.Timestamp("2022-01-01")).dt.days / 365.25
    table["after_drop"] = (table["date"] >= DOWNTOWN_DROP).astype(int)
    days_open = (table["date"] - pd.Timestamp(FALLS_OPENING)).dt.days
    table["ramp"] = (days_open / FALLS_RAMP_DAYS).clip(0, 1)
    return table


def prepare_history(sales):
    """Usable open days, with actual weather and sales restated at constant prices."""
    usable = (sales["open"] == 1) & sales["total_sales"].notna() & (sales["date"] >= TRAINING_START)
    history = sales[usable].copy()
    history["temp"] = history["temp_high_c"]
    history["rain"] = (history["weather"] == "rain").astype(float)
    history["snow"] = (history["weather"] == "snow").astype(float)
    history = add_model_columns(history)
    history["log_sales"] = np.log(history["total_sales"] / price_level(history["date"]))
    return history


def fit_store(history, store_id, falls_growth=0.0):
    """Fit one store's regression. Returns the model and the yearly growth it uses."""
    data = history[history["store_id"] == store_id].copy()
    if store_id == "S05":
        # Too new to measure its own growth: use Niagara-on-the-Lake's, the other tourist store
        data["log_sales"] = data["log_sales"] - falls_growth * data["years"]
        return smf.ols(f"log_sales ~ {EFFECTS} + ramp", data).fit(), falls_growth
    extra = " + years + after_drop" if store_id == "S01" else " + years"
    model = smf.ols(f"log_sales ~ {EFFECTS}{extra}", data).fit()
    return model, model.params["years"]


def fit_all_stores(sales):
    """Fit a regression for each store. Returns {store_id: (model, growth)}."""
    history = prepare_history(sales)
    models = {}
    for store_id in sorted(history["store_id"].unique()):
        falls_growth = models["S03"][1] if store_id == "S05" else 0.0
        models[store_id] = fit_store(history, store_id, falls_growth)
    return models


def predict_sales(models, calendar):
    """Forecast dollars for each calendar row. `calendar` needs temp, rain and snow columns."""
    calendar = add_model_columns(calendar)
    calendar["forecast"] = 0.0  # closed days stay at zero
    for store_id, (model, growth) in models.items():
        rows = (calendar["store_id"] == store_id) & (calendar["open"] == 1)
        if not rows.any():
            continue
        days = calendar[rows]
        log_sales = model.predict(days)
        if store_id == "S05":
            log_sales = log_sales + growth * days["years"]
        # Undoing a log gives a typical day, slightly below the average day; this corrects it
        correction = np.exp(model.resid).mean()
        calendar.loc[rows, "forecast"] = (
            np.exp(log_sales) * correction * price_level(days["date"]))
    return calendar


def weekly_error(table):
    """The project's score: average weekly % error over store-weeks with sales."""
    weekly = table.groupby(["store_id", "week_start"])[["total_sales", "forecast"]].sum()
    weekly = weekly[weekly["total_sales"] > 0]
    error = (weekly["total_sales"] - weekly["forecast"]).abs() / weekly["total_sales"] * 100
    return error


def test_on_2025(sales):
    """Fit on data up to 2024, forecast 2025 with typical weather, and measure the misses.

    Niagara Falls is left out: it had only seven months of history by then.
    """
    established = sales[sales["store_id"] != "S05"]
    past = established[established["date"] < "2025-01-01"]
    actual = established[established["date"].dt.year == 2025]
    forecast = predict_sales(fit_all_stores(past), add_typical_weather(actual, past))
    known = forecast[forecast["total_sales"].notna()]  # skip the few missing days
    return weekly_error(known)
