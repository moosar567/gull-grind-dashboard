"""Create forecast_2026.csv with typical weather. Run: python make_forecast_file.py"""
from data_tools import load_calendar_2026, load_sales
from forecast_model import add_typical_weather, fit_all_stores, predict_sales

sales = load_sales()
calendar = add_typical_weather(load_calendar_2026(), sales)
forecast = predict_sales(fit_all_stores(sales), calendar)

output = forecast[["date", "store_id"]].copy()
output["forecast_total_sales"] = forecast["forecast"].round(2)

assert len(output) == 1825, "The file must have one row per 2026 calendar row"
assert output["forecast_total_sales"].notna().all(), "The file must have no missing values"
assert (output.loc[forecast["open"] == 0, "forecast_total_sales"] == 0).all()

output.to_csv("forecast_2026.csv", index=False, date_format="%Y-%m-%d", float_format="%.2f")
print(f"Saved {len(output)} rows. Total 2026 forecast: ${output['forecast_total_sales'].sum():,.0f}")
