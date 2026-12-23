# Gull & Grind Sales Dashboard

## What the app does
It lets an analyst explore four years of daily sales for the five Gull & Grind stores and see a sales forecast for every store and day of 2026. No coding is needed.

To start it:

```
pip install -r requirements.txt
streamlit run app.py
```
If `streamlit` is not found, open a new terminal or run `python -m streamlit run app.py`.

## How to use each page
Choose stores, dates and a measure in the sidebar. Every chart on the history pages follows those choices.

- **Overview:** totals compared with a year earlier, a ranking of stores and a map.
- **Trends:** daily, weekly or monthly totals, one line per store.
- **Patterns:** the average open day by weekday, month, holiday, festival or Brock session.
- **Weather:** how sales move with temperature, and dry days against rainy and snowy days.
- **Efficiency:** sales per customer, customers per staff hour, and whether promotions pay off.
- **2026 forecast:** 2025 beside 2026, summer weather sliders, a one-day planner and how good the forecast is.
- **About the data:** closed days, missing values and what was done about them.

## Forecast method and model fit
Each store has its own regression on its open days. It explains sales using weekday, month, holiday, festival, Brock session, promotion, temperature, rain, snow and yearly growth. Closed days in the 2026 calendar are forecast as zero, and the default weather is the 2022–2025 average for that time of year.

One regression for all stores does not suit these data. When 2025 was hidden and forecast from earlier years, one shared regression missed weekly sales by about 40%, separate regressions by 6.2%.

| Store | R-squared | Average weekly miss in the 2025 test |
| --- | --- | --- |
| Downtown St. Catharines | 0.82 | 4.2% |
| Port Dalhousie Waterfront | 0.93 | 10.2% |
| Niagara-on-the-Lake | 0.94 | 6.3% |
| Brock University Campus | 0.96 | 5.9% |
| Niagara Falls Clifton Hill | 0.96 | Too new to test |

An R-squared of 0.93 means the model explains 93% of the ups and downs in daily sales, measured in percentage terms. The 2025 test was also used to choose between versions of the model, so 2026 errors may be somewhat larger.

Not every year of history describes 2026:

- **January to March 2022** is left out because sales were unusually weak everywhere.
- **Downtown** fell about 15% in mid-September 2024 and stayed lower, so the forecast starts from the lower level.
- **Niagara Falls** took about five months to build up after opening. It is too new to measure its own growth, so it uses Niagara-on-the-Lake's.

**Price increase:** past price rises, estimated from jumps in sales per customer, are removed before growth is measured. The 3% increase is then added once, from April 1, 2026, so it is not counted twice.

To recreate `forecast_2026.csv`, run `python make_forecast_file.py`.

## Closed days and missing values
- 1,111 store-days were closed. They are recorded as zeros and left out of every average.
- 8 open days have no sales or customers recorded. They are left out, not treated as zero.
- 7 days have no temperature. Each is filled with the average of the days before and after.

## AI-use statement
- **Claude (Anthropic)** assisted with writing of the code, including the dashboard (`app.py`), the data cleaning (`data_tools.py`) and the forecast model (`forecast_model.py`). It also produced `forecast_2026.csv`.

