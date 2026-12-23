"""Gull & Grind Sales Dashboard. Run with: streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from data_tools import (DAY_NAMES, MEASURES, MONTH_NAMES, SESSION_NAMES,
                        load_calendar_2026, load_sales, load_stores, open_days)
from forecast_model import (PRICE_INCREASES, add_typical_weather, fit_all_stores,
                            predict_sales, test_on_2025)

st.set_page_config(page_title="Gull & Grind Sales Dashboard", page_icon="☕", layout="wide")

STORE_COLOURS = {
    "Downtown St. Catharines": "#2a78d6",
    "Port Dalhousie Waterfront": "#1baf7a",
    "Niagara-on-the-Lake": "#eda100",
    "Brock University Campus": "#e34948",
    "Niagara Falls Clifton Hill": "#4a3aa7",
}
# The same colour always means the same store, whichever stores are selected
STORE_SCALE = alt.Scale(domain=list(STORE_COLOURS), range=list(STORE_COLOURS.values()))
STORE_COLOUR = alt.Color("store_name:N", title="Store", scale=STORE_SCALE,
                         legend=alt.Legend(orient="top", columns=3, labelLimit=300))


# ---------- Loading (cached, so the app only does the slow work once) ----------

@st.cache_data
def get_data():
    return load_sales(), load_stores(), load_calendar_2026()


@st.cache_resource
def get_models():
    return fit_all_stores(load_sales())


@st.cache_data
def get_2025_test():
    return test_on_2025(load_sales())


# ---------- Small helpers ----------

def money(value):
    # The backslash stops Streamlit reading $...$ as a maths formula
    return f"\\${value:,.0f}"


def show_value(value, measure):
    return f"{value:,.0f}" if measure == "customers" else money(value)


def percent_change(new, old):
    return (new / old - 1) * 100 if old else np.nan


def direction(change):
    return f"up {change:.1f}%" if change >= 0 else f"down {abs(change):.1f}%"


def store_bars(table, x_column, x_title, y_title, order):
    """Grouped bars: one group per category, one bar per store."""
    return alt.Chart(table).mark_bar().encode(
        x=alt.X(f"{x_column}:N", title=x_title, sort=order, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("store_name:N", sort=list(STORE_COLOURS)),
        y=alt.Y("average:Q", title=y_title),
        color=STORE_COLOUR,
        tooltip=[alt.Tooltip("store_name:N", title="Store"),
                 alt.Tooltip(f"{x_column}:N", title=x_title),
                 alt.Tooltip("average:Q", title=y_title, format=",.0f"),
                 alt.Tooltip("days:Q", title="Open days averaged")])


# ---------- Pages about the history ----------

def overview_page(days, sales, stores, chosen_stores, start, end, measure):
    st.title("How is each store doing?")

    # A fair comparison needs the store to have been open for the whole earlier period
    year = pd.DateOffset(years=1)
    earlier = open_days(sales)
    earlier = earlier[earlier["date"].between(start - year, end - year)
                      & earlier["store_name"].isin(chosen_stores)]
    opened = stores.set_index("store_name")["opened"]
    has_history = start - year >= sales["date"].min()
    comparable = [s for s in chosen_stores if has_history and opened[s] <= start - year and s in set(days["store_name"]) & set(earlier["store_name"])]
    now_same = days[days["store_name"].isin(comparable)]
    then_same = earlier[earlier["store_name"].isin(comparable)]

    if comparable:
        change = percent_change(now_same["total_sales"].sum(), then_same["total_sales"].sum())
        st.subheader(f"Combined sales are {direction(change)} on a year earlier")

    def totals(table):
        customers = table["customers"].sum()
        return [table["total_sales"].sum(), customers,
                table["total_sales"].sum() / customers if customers else np.nan,
                customers / table["staff_hours"].sum() if customers else np.nan]

    labels = ["Total sales", "Customers", "Sales per customer", "Customers per staff hour"]
    formats = ["${:,.0f}", "{:,.0f}", "${:,.2f}", "{:,.1f}"]
    current, same_now, same_then = totals(days), totals(now_same), totals(then_same)
    for column, label, style, value, new, old in zip(
            st.columns(4), labels, formats, current, same_now, same_then):
        delta = f"{percent_change(new, old):+.1f}% vs a year earlier" if comparable else None
        column.metric(label, style.format(value), delta)

    left_out = [s for s in chosen_stores if s not in comparable]
    if not has_history:
        st.caption("No comparison is shown because the data start in January 2022. "
                   "Choose dates from 2023 onward to compare with a year earlier.")
    elif left_out:
        st.caption(f"The totals include every store you chose. The changes leave out "
                   f"{', '.join(left_out)}, which had not been open for the whole earlier period.")
    else:
        st.caption("Each change adds up the stores you chose and compares them with the same dates one year earlier, so bigger stores count for more.")

    table = days.groupby("store_name").agg(
        value=(measure, "sum"), sales=("total_sales", "sum"), customers=("customers", "sum"),
        hours=("staff_hours", "sum"), open_days=("date", "count"))
    table["before"] = then_same.groupby("store_name")[measure].sum()
    table["change"] = percent_change_column(table["value"], table["before"])

    left, right = st.columns(2)
    with left:
        st.altair_chart(alt.Chart(table.reset_index()).mark_bar().encode(
            x=alt.X("value:Q", title=MEASURES[measure]),
            y=alt.Y("store_name:N", title="Store", sort="-x", axis=alt.Axis(labelLimit=220)),
            color=alt.Color("store_name:N", legend=None, scale=STORE_SCALE),
            tooltip=[alt.Tooltip("store_name:N", title="Store"),
                     alt.Tooltip("value:Q", title=MEASURES[measure], format=",.0f")],
        ).properties(title=f"{MEASURES[measure]} by store", height=320))
        st.caption("Longer bars mean more over the dates you chose.")
    with right:
        st.markdown(f"**Where the stores are: {MEASURES[measure].lower()}**")
        places = stores[stores["store_name"].isin(table.index)].copy()
        share = places["store_name"].map(table["value"]) / table["value"].max()
        places["size"] = 400 + 1700 * share
        places["colour"] = places["store_name"].map(STORE_COLOURS)
        st.map(places, latitude="latitude", longitude="longitude",
               size="size", color="colour", height=320, zoom=9)
        st.caption("Bigger circles mean a higher figure; colours match the bars on the left.")

    summary = pd.DataFrame({
        "Store": table.index,
        MEASURES[measure]: table["value"].map("{:,.0f}".format),
        "Change on a year earlier": table["change"].map(
            lambda c: "No full earlier period" if pd.isna(c) else f"{c:+.1f}%"),
        "Sales per customer ($)": (table["sales"] / table["customers"]).map("{:.2f}".format),
        "Customers per staff hour": (table["customers"] / table["hours"]).map("{:.1f}".format),
        "Open days": table["open_days"],
    })
    st.dataframe(summary, hide_index=True)


def percent_change_column(new, old):
    return (new / old - 1) * 100


def trends_page(days, measure):
    st.title("How are sales moving over time?")
    grain = st.radio("Show totals by", ["Day", "Week", "Month"], index=1, horizontal=True)
    days = days.copy()
    if grain == "Day":
        days["period"] = days["date"]
    elif grain == "Week":
        days["period"] = days["week_start"]
    else:
        days["period"] = days["date"].dt.to_period("M").dt.to_timestamp()
    totals = days.groupby(["store_name", "period"], as_index=False)[measure].sum()

    # Add the closed periods as gaps so a line does not run across a seasonal closure
    grid = pd.MultiIndex.from_product(
        [totals["store_name"].unique(), sorted(totals["period"].unique())],
        names=["store_name", "period"])
    totals = totals.set_index(["store_name", "period"]).reindex(grid).reset_index()

    best = totals.loc[totals[measure].idxmax()]
    when = {"Day": f"{best['period']:%B %d, %Y}", "Week": f"the one starting {best['period']:%B %d, %Y}",
            "Month": f"{best['period']:%B %Y}"}[grain]
    st.subheader(f"The biggest {grain.lower()} was {when}, at {best['store_name']}: "
                 f"{show_value(best[measure], measure)}")
    st.altair_chart(alt.Chart(totals).mark_line(point=grain == "Month").encode(
        x=alt.X("period:T", title="Date" if grain == "Day" else f"{grain} starting"),
        y=alt.Y(f"{measure}:Q", title=f"{MEASURES[measure]} per {grain.lower()}"),
        color=STORE_COLOUR,
        tooltip=[alt.Tooltip("store_name:N", title="Store"),
                 alt.Tooltip("period:T", title="Starting", format="%b %d, %Y"),
                 alt.Tooltip(f"{measure}:Q", title=MEASURES[measure], format=",.0f")],
    ).properties(title=f"{MEASURES[measure]} by {grain.lower()}", height=430))
    st.caption("Each line is one store; a gap means the store was closed or its sales were not "
               "recorded. The first and last points can be low if your dates cut a period short.")


def patterns_page(days, measure):
    st.title("When are we busy and when are we quiet?")
    choice = st.selectbox("Compare average open days by",
                          ["Day of week", "Month", "Holiday", "Festival", "Brock session"])
    days = days.copy()
    ordinary = "Ordinary day"
    if choice == "Day of week":
        days["group"], order = days["weekday"].map(lambda d: DAY_NAMES[d]), DAY_NAMES
    elif choice == "Month":
        days["group"], order = days["month"].map(lambda m: MONTH_NAMES[m - 1]), MONTH_NAMES
    elif choice == "Brock session":
        days["group"], order = days["brock_session"].map(SESSION_NAMES), list(SESSION_NAMES.values())
    else:
        column = "holiday" if choice == "Holiday" else "event"
        days["group"] = days[column].replace("None", ordinary)
        order = [ordinary] + list(days.loc[days[column] != "None", column].unique())

    averages = days.groupby(["store_name", "group"], as_index=False).agg(
        average=(measure, "mean"), days=("date", "count"))
    overall = days.groupby("group")[measure].mean()
    if len(overall) > 1:
        top, low = overall.idxmax(), overall.idxmin()
        st.subheader(f"Busiest: {top} ({show_value(overall[top], measure)} per store per day). "
                     f"Quietest: {low} ({show_value(overall[low], measure)}).")
    else:
        st.info("Your dates include only one group. Choose a longer date range to compare.")
    st.altair_chart(store_bars(averages, "group", choice, f"Average {MEASURES[measure].lower()} per open day",
                               order).properties(
        title=f"Average open day by {choice.lower()}", height=430))
    st.caption("Taller bars mean busier days. Closed days are left out, so a missing bar means "
               "the store was closed or the period is outside your dates.")
    if choice in ("Holiday", "Festival"):
        st.info("These days are few and fall in different seasons, so part of the gap is the time "
                "of year. For a steadier picture, set the dates to all four years.")


def weather_page(days, measure):
    st.title("How much does the weather matter?")
    low, high = float(np.floor(days["temp_high_c"].min())), float(np.ceil(days["temp_high_c"].max()))
    if low < high:
        chosen = st.slider("Daily high temperature to include (°C)", low, high, (low, high), 1.0)
        days = days[days["temp_high_c"].between(*chosen)]
    if days.empty:
        st.warning("No open days in that temperature range. Widen the slider.")
        return

    slopes = []
    percent_slopes = {}
    for store, group in days.groupby("store_name"):
        if len(group) > 10 and group["temp_high_c"].nunique() > 1 and group[measure].mean() > 0:
            slope = np.polyfit(group["temp_high_c"], group[measure], 1)[0]
            percent_slopes[store] = slope / group[measure].mean() * 100
            slopes.append({"Store": store,
                           "Change per 1 °C warmer": f"{slope:+,.1f}",
                           "As % of an average day": f"{percent_slopes[store]:+.1f}%"})
    if percent_slopes:
        most = max(percent_slopes, key=lambda name: abs(percent_slopes[name]))
        st.subheader(f"{most} moves most with temperature: "
                     f"{percent_slopes[most]:+.1f}% for each extra degree")
    st.altair_chart(alt.Chart(days).mark_circle(size=28, opacity=0.4).encode(
        x=alt.X("temp_high_c:Q", title="Daily high temperature (°C)"),
        y=alt.Y(f"{measure}:Q", title=f"{MEASURES[measure]} per day"),
        color=STORE_COLOUR,
        tooltip=[alt.Tooltip("store_name:N", title="Store"),
                 alt.Tooltip("date:T", title="Date", format="%a %b %d, %Y"),
                 alt.Tooltip("temp_high_c:Q", title="High (°C)", format=".1f"),
                 alt.Tooltip(f"{measure}:Q", title=MEASURES[measure], format=",.0f")],
    ).properties(title=f"{MEASURES[measure]} and temperature", height=400))
    st.caption("Each dot is one store on one open day; dots rising to the right mean warmer days "
               "are busier.")

    if slopes:
        st.markdown(f"**{MEASURES[measure]}: average change for each extra degree**")
        st.dataframe(pd.DataFrame(slopes), hide_index=True)
        st.caption("Warm days are also summer and tourist days, so this is not the effect of "
                   "temperature alone. The Forecast page separates the two.")

    wet = days.copy()
    wet["group"] = np.where(wet["weather"] == "rain", "Rainy",
                            np.where(wet["weather"] == "snow", "Snowy", "Dry"))
    averages = wet.groupby(["store_name", "group"], as_index=False).agg(
        average=(measure, "mean"), days=("date", "count"))
    st.altair_chart(store_bars(averages, "group", "Weather", f"Average {MEASURES[measure].lower()} per open day",
                               ["Dry", "Rainy", "Snowy"]).properties(
        title="Dry, rainy and snowy days", height=340))
    # Compare like with like: rain in July against dry days in July, not against January
    monthly = wet.pivot_table(index=["store_name", "month"], columns="group", values=measure)
    note = ""
    if {"Dry", "Rainy"} <= set(monthly.columns):
        both = monthly.dropna(subset=["Dry", "Rainy"])
        gap = (both["Rainy"].groupby("store_name").mean()
               / both["Dry"].groupby("store_name").mean() - 1) * 100
        if len(gap):
            note = (f" Comparing within the same months, rain costs {gap.idxmin()} the most: "
                    f"{gap.min():+.0f}%.")
    st.caption("A rainy bar shorter than the dry bar means rain keeps customers away." + note)


def efficiency_page(days, measure):
    st.title("Are we running efficiently?")
    choice = st.radio("Track", ["Sales per customer ($)", "Customers per staff hour"], horizontal=True)
    monthly = days.assign(period=days["date"].dt.to_period("M").dt.to_timestamp())
    monthly = monthly.groupby(["store_name", "period"], as_index=False)[
        ["total_sales", "customers", "staff_hours"]].sum()
    monthly["value"] = (monthly["total_sales"] / monthly["customers"]
                        if choice.startswith("Sales") else monthly["customers"] / monthly["staff_hours"])
    sums = days.groupby("store_name")[["total_sales", "customers", "staff_hours"]].sum()
    if choice.startswith("Sales"):
        ratio, label = sums["total_sales"] / sums["customers"], "earns the most per customer: \\${:.2f}"
    else:
        ratio, label = sums["customers"] / sums["staff_hours"], "serves the most customers per staff hour: {:.1f}"
    st.subheader(f"{ratio.idxmax()} {label.format(ratio.max())}")
    st.altair_chart(alt.Chart(monthly).mark_line(point=True).encode(
        x=alt.X("period:T", title="Month"),
        y=alt.Y("value:Q", title=choice, scale=alt.Scale(zero=False)),
        color=STORE_COLOUR,
        tooltip=[alt.Tooltip("store_name:N", title="Store"),
                 alt.Tooltip("period:T", title="Month", format="%B %Y"),
                 alt.Tooltip("value:Q", title=choice, format=",.2f")],
    ).properties(title=f"{choice} by month", height=360))
    st.caption("Higher is better, and the vertical axis does not start at zero, so small changes "
               "look bigger than they are.")

    st.subheader("Do promotion days pay off?")
    # Holidays and festivals would distort the comparison, so leave them out
    plain = days[(days["holiday"] == "None") & (days["event"] == "None")].copy()
    plain["group"] = np.where(plain["promo"] == 1, "Promotion day", "Ordinary day")
    plain["day"] = plain["weekday"].map(lambda d: DAY_NAMES[d])
    averages = plain.groupby(["day", "group"], as_index=False).agg(
        average=(measure, "mean"), days=("date", "count"))
    y_title = f"Average {MEASURES[measure].lower()} per open day"
    st.altair_chart(alt.Chart(averages).mark_bar().encode(
        x=alt.X("day:N", title="Day of week", sort=DAY_NAMES, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("group:N", sort=["Ordinary day", "Promotion day"]),
        y=alt.Y("average:Q", title=y_title),
        color=alt.Color("group:N", title="Type of day", legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Ordinary day", "Promotion day"],
                                        range=["#9aa5b1", "#eb6834"])),
        tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("group:N", title="Type of day"),
                 alt.Tooltip("average:Q", title=y_title, format=",.0f"),
                 alt.Tooltip("days:Q", title="Open days averaged")],
    ).properties(title="Promotion days and ordinary days, same weekday", height=340))
    st.caption("Compare the two bars within each weekday. Promotion days are few and vary by store "
               "and season, so choose one store and a long date range before drawing conclusions.")

    store_names = days.drop_duplicates("store_id").set_index("store_id")["store_name"]
    models = get_models()
    effects = pd.DataFrame([
        {"Store": name, "Sales on a promotion day": f"{(np.exp(models[s][0].params['promo']) - 1) * 100:+.0f}%"}
        for s, name in store_names.items()])
    st.markdown("**Promotion effect after allowing for season, weekday and weather**")
    st.dataframe(effects, hide_index=True)
    st.caption("From the forecast model, using all history since April 2022 whatever dates you "
               "chose. This is sales, not profit: the data do not include costs.")


# ---------- Forecast page ----------

def forecast_page(sales, stores, calendar, chosen_stores):
    st.title("What should we expect in 2026?")
    left, right = st.columns(2)
    warmer = left.slider("Summer temperature compared with typical (°C, June to August)",
                         -5.0, 5.0, 0.0, 0.5)
    rainier = right.slider("Summer rainy days compared with typical (days a month, June to August)",
                           -5, 10, 0)

    models = get_models()
    typical = predict_sales(models, add_typical_weather(calendar, sales))
    scenario = predict_sales(models, add_typical_weather(calendar, sales, warmer, rainier / 30.7))
    names = stores.set_index("store_id")["store_name"]
    chosen_ids = names[names.isin(chosen_stores)].index
    typical = typical[typical["store_id"].isin(chosen_ids)]
    scenario = scenario[scenario["store_id"].isin(chosen_ids)]
    actual = open_days(sales)
    actual = actual[(actual["date"].dt.year == 2025) & actual["store_id"].isin(chosen_ids)]

    total, base, last_year = scenario["forecast"].sum(), typical["forecast"].sum(), actual["total_sales"].sum()
    st.subheader(f"2026 sales of {money(total)}, {direction(percent_change(total, last_year))} on 2025")
    columns = st.columns(3)
    columns[0].metric("2026 forecast", f"${total:,.0f}")
    columns[1].metric("2025 actual", f"${last_year:,.0f}")
    columns[2].metric("Effect of your weather choices", f"${total - base:+,.0f}".replace("$-", "-$").replace("$+", "+$"),
                      f"{percent_change(total, base):+.1f}% vs typical weather")

    grain = st.radio("Show by", ["Week", "Month"], horizontal=True)
    comparison = compare_years(actual, scenario, typical, grain)
    
    long = comparison.melt("period", ["2025 actual", "2026 forecast", "2026 typical weather"],
                           "Series", "sales").dropna()
    if not warmer and not rainier:
        long = long[long["Series"] != "2026 typical weather"]
    series = ["2025 actual", "2026 forecast", "2026 typical weather"]
    st.altair_chart(alt.Chart(long).mark_line(point=grain == "Month").encode(
        x=alt.X("period:T", title=f"{grain} starting (2026 calendar)", axis=alt.Axis(format="%b %d")),
        y=alt.Y("sales:Q", title=f"Total sales ($) per {grain.lower()}"),
        color=alt.Color("Series:N", title="", legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=series, range=["#9aa5b1", "#2a78d6", "#eda100"])),
        tooltip=[alt.Tooltip("Series:N", title="Line"),
                 alt.Tooltip("period:T", title=f"{grain} starting", format="%b %d"),
                 alt.Tooltip("sales:Q", title="Total sales ($)", format=",.0f")],
    ).properties(title=f"2025 actual and 2026 forecast by {grain.lower()}", height=400))
    st.caption("Where the 2026 line is above the 2025 line, we expect to sell more than last year. "
               "The first and last weeks are low because they are only partly in the year.")

    table = comparison.copy()
    table["Change"] = percent_change_column(table["2026 forecast"], table["2025 actual"]).map(
        lambda c: "" if pd.isna(c) or np.isinf(c) else f"{c:+.1f}%")
    table["period"] = table["period"].dt.strftime("%b %d" if grain == "Week" else "%B")
    for column in ("2025 actual", "2026 forecast"):
        table[column] = table[column].map(lambda v: "" if pd.isna(v) else f"${v:,.0f}")
    st.dataframe(table[["period", "2025 actual", "2026 forecast", "Change"]].rename(
        columns={"period": f"{grain} starting" if grain == "Week" else "Month"}), hide_index=True)

    download = scenario[["date", "store_name", "forecast"]].copy()
    download["date"] = download["date"].dt.strftime("%Y-%m-%d")
    download["forecast"] = download["forecast"].round(2)
    download.columns = ["Date", "Store", "Forecast total sales ($)"]
    st.download_button("Download this daily forecast as a spreadsheet", download.to_csv(index=False),
                       "gull_grind_2026_scenario.csv", "text/csv")

    day_planner(models, sales, calendar, chosen_stores)
    model_explanation(models, names)


def compare_years(actual, scenario, typical, grain):
    """Line up 2025 and 2026 by week (same weekdays, 364 days apart) or by month."""
    if grain == "Week":
        # 52 weeks exactly, so Mondays are compared with Mondays
        shifted = actual[actual["date"] + pd.Timedelta(days=364) >= "2026-01-01"]
        before = shifted.groupby(shifted["week_start"] + pd.Timedelta(days=364))["total_sales"].sum()
        after, base = (t.groupby("week_start")["forecast"].sum() for t in (scenario, typical))
    else:
        def month_start(table):
            return pd.to_datetime(table["month"].map("2026-{:02d}-01".format))
        before = actual.groupby(month_start(actual))["total_sales"].sum()
        after, base = (t.groupby(month_start(t))["forecast"].sum() for t in (scenario, typical))
    table = pd.DataFrame({"2025 actual": before, "2026 forecast": after, "2026 typical weather": base})
    return table.rename_axis("period").reset_index()


def day_planner(models, sales, calendar, chosen_stores):
    st.header("Plan one day")
    st.write("Enter the weather forecast for a day to see what to expect.")
    first, second, third, fourth = st.columns(4)
    store = first.selectbox("Store", chosen_stores)
    date = second.date_input("Day in 2026", pd.Timestamp("2026-07-11").date(),
                             min_value=pd.Timestamp("2026-01-01").date(),
                             max_value=pd.Timestamp("2026-12-31").date())
    day = calendar[(calendar["store_name"] == store) & (calendar["date"] == pd.Timestamp(date))]
    typical = add_typical_weather(day, sales)
    high = third.slider("Forecast high (°C)", -20, 38, int(round(typical["temp"].iloc[0])),
                        key=f"high {date}")
    sky = fourth.radio("Rain or snow?", ["Dry", "Rain", "Snow"])
    if day["open"].iloc[0] == 0:
        st.info(f"{store} is planned to be closed on {date:%A, %B %d}, so the forecast is zero.")
        return
    planned = typical.assign(temp=float(high), rain=float(sky == "Rain"), snow=float(sky == "Snow"))
    expected = predict_sales(models, planned)["forecast"].iloc[0]
    usual = predict_sales(models, typical)["forecast"].iloc[0]
    st.metric(f"{store}, {date:%A, %B %d}", f"${expected:,.0f}",
              f"{percent_change(expected, usual):+.0f}% vs typical weather for that date")


def model_explanation(models, names):
    st.header("How good is this forecast?")
    errors = get_2025_test()
    by_store = errors.groupby("store_id").mean()
    st.write(f"We tested the method by hiding 2025 and forecasting it from earlier years. "
             f"On average it missed a store's weekly sales by **{errors.mean():.1f}%**.")
    fit = pd.DataFrame([
        {"Store": names[s], "Fit to history (R-squared)": f"{model.rsquared:.2f}",
         "Average weekly miss in the 2025 test": f"{by_store[s]:.1f}%" if s in by_store
         else "Too new to test"}
        for s, (model, _) in models.items()])
    st.dataframe(fit, hide_index=True)
    st.caption("R-squared runs from 0 to 1. A value of 0.93 means the model explains 93% of the "
               "ups and downs in daily sales (measured in percentage terms); the rest is chance or "
               "things we do not record.")
    st.markdown(
        "**How it works.** Each store has its own regression, because their weeks and seasons "
        "differ. It measures how sales change with the day of week, month, holidays, festivals, "
        "Brock's calendar, promotions, temperature and rain, plus steady yearly growth. "
        "Days marked closed in the 2026 calendar are forecast as zero.\n\n"
        "**The 3% price increase.** Past price rises are removed from the history before growth is "
        "measured, so growth means more business, not higher prices. The 3% is then added once, "
        "from April 1, 2026.\n\n"
        "**Two things to watch.** Downtown's sales fell suddenly in September 2024; the forecast "
        "starts from the lower level and assumes normal growth from there. Niagara Falls is too "
        "new to measure its own growth, so it borrows Niagara-on-the-Lake's.")


# ---------- About the data ----------

def about_page(sales, stores):
    st.title("About the data")
    st.write("The data cover January 1, 2022 to December 31, 2025, one row for each store and day. "
             "They are simulated, not real sales.")

    st.header("Closed days")
    closed = sales[sales["open"] == 0]
    st.write(f"**{len(closed):,} of {len(sales):,} store-days were closed.** They are recorded as zero "
             "sales. We leave them out of every average, because a closed day is not a slow day.")
    counts = closed.groupby(["store_name", closed["date"].dt.year]).size().unstack(fill_value=0)
    counts = counts.reindex(stores["store_name"]).astype(int)
    counts.columns = [str(year) for year in counts.columns]
    st.dataframe(counts.rename_axis("Closed days by store").reset_index(), hide_index=True)
    st.write("Port Dalhousie closes from November to March, and the Brock store closes on weekends and "
             "holidays. Downtown was also closed from February 13 to 26, 2023. Niagara Falls shows no "
             "closed days before 2024 because it opened on May 17, 2024.")

    st.header("Missing values")
    missing = sales[(sales["open"] == 1) & sales["total_sales"].isna()]
    temperature_days = sales.loc[sales["temp_was_missing"], "date"].nunique()
    st.write(f"**{len(missing)} open days have no customers or sales recorded.** We leave them out "
             "instead of guessing or counting them as zero, so totals that include them are slightly low:")
    st.dataframe(pd.DataFrame({"Date": missing["date"].dt.strftime("%B %d, %Y"),
                               "Store": missing["store_name"]}), hide_index=True)
    st.write(f"**{temperature_days} days have no temperature.** We filled each one with the average of "
             "the day before and the day after.")

    st.header("Choices behind the forecast")
    past = [f"{increase:.0%} in {pd.Timestamp(start):%B %Y}"
            for start, increase in PRICE_INCREASES.items() if start < "2026"]
    st.markdown(
        "- **January to March 2022 is not used.** Sales were unusually weak in every store then.\n"
        f"- **Past price increases are our estimates:** {', '.join(past)}. Sales per customer jump at "
        "these dates in every store. Please check them against your price list.\n"
        "- **Typical weather** is the average high for that time of year in 2022–2025, and the "
        "usual share of rainy and snowy days in that month.")


# ---------- Page layout ----------

def history_controls(sales):
    """Sidebar controls shared by the history pages."""
    first, last = sales["date"].min().date(), sales["date"].max().date()
    dates = st.sidebar.date_input("Dates", (pd.Timestamp("2025-01-01").date(), last),
                                  min_value=first, max_value=last)
    if len(dates) < 2:
        st.info("Choose an end date to continue.")
        st.stop()
    measure = st.sidebar.selectbox("Measure", list(MEASURES), format_func=MEASURES.get)
    return pd.Timestamp(dates[0]), pd.Timestamp(dates[1]), measure


def main():
    sales, stores, calendar = get_data()
    st.sidebar.title("☕ Gull & Grind")
    page = st.sidebar.radio("Page", ["Overview", "Trends", "Patterns", "Weather", "Efficiency",
                                     "2026 forecast", "About the data"])
    if page == "About the data":
        about_page(sales, stores)
        return

    chosen_stores = st.sidebar.multiselect("Stores", list(stores["store_name"]),
                                           default=list(stores["store_name"]))
    if not chosen_stores:
        st.info("Choose at least one store in the sidebar.")
        return
    if page == "2026 forecast":
        forecast_page(sales, stores, calendar, chosen_stores)
        return

    start, end, measure = history_controls(sales)
    days = open_days(sales)
    days = days[days["store_name"].isin(chosen_stores) & days["date"].between(start, end)]
    if days.empty:
        st.info("The stores you chose were closed on all of these dates. Try a longer date range.")
        return

    if page == "Overview":
        overview_page(days, sales, stores, chosen_stores, start, end, measure)
    elif page == "Trends":
        trends_page(days, measure)
    elif page == "Patterns":
        patterns_page(days, measure)
    elif page == "Weather":
        weather_page(days, measure)
    else:
        efficiency_page(days, measure)


main()
