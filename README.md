# Energy Forecaster

Forecasts daily electricity use and spend for each household (`LCLid`) in the Kaggle
[Smart meters in London](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) dataset,
priced with the real Low Carbon London tariffs, and writes the results as CSVs ready for a Power BI model.

## Run

```
pip install -r requirements.txt
python energy_forecast.py
```

Inputs:
- `data/archive/`: the extracted Kaggle download.
- `data/tariffs.xlsx`: the tariffs from the [London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d).

Output: `output/`. The run takes about two minutes.

## Method

A seasonal profile forecast with a recent-level adjustment. It uses no machine learning.

1. **Clean.** Daily totals come from `daily_dataset.csv`. Days with fewer than 46 of 48 half-hour readings are dropped. Days with 46–47 readings are scaled up to 48.
2. **Profile.** For each household, the mean daily kWh by calendar month × day type. The day types are *Weekday* and *Weekend/Holiday*, using England & Wales bank holidays.
3. **Level factor.** Actual kWh over the last 8 weeks of training ÷ what the profile expected for those weeks. It is clipped to 0.5–2.0.
4. **Forecast.** Daily kWh = profile × level factor. If a household has no history for a month, its base level is multiplied by the seasonal index of its Acorn group.
5. **Spend.** See *Tariffs* below.

| Run | Train to | Forecast period |
|---|---|---|
| Backtest | 2013-11-30 | Dec 2013 – Feb 2014 (compared to actuals) |
| Forecast | 2014-02-28 | Mar 2014 – Feb 2015 |

Only households with data in the last 28 days before the training cut-off are forecast. About 500 households left the trial early, so they appear in the actuals but are not forecast.

**Bank holidays.** The supplied `uk_bank_holidays.csv` has day/month swaps and no 2015 dates, so a corrected list is hard-coded in the script.

## Tariffs

The rates come from `data/tariffs.xlsx` (`TariffRates` sheet). There is no standing charge.

| Households (`stdorToU`) | Tariff | Rate (p/kWh) |
|---|---|---|
| Std (4,443) | Flat | 14.228 |
| ToU (1,123) | Dynamic time of use (dToU): High | 67.20 |
| | dToU: Normal | 11.76 |
| | dToU: Low | 3.99 |

The `TariffDateTime` sheet gives the dToU band (High / Normal / Low) for every half-hour of 2013, the trial year. High and Low events were announced a day ahead, so they move from day to day: High is mostly 17:00–23:00, and Low is mostly overnight and midday.

**How ToU spend is calculated.** Each day's kWh is spread over its 48 half-hours. The kWh in each band is then priced at that band's rate.
- **Actuals:** the spread is the day's own half-hourly readings (`hhblock_dataset`).
- **Forecast and backtest:** the spread is the household's typical half-hourly shape for that month and day type. The shape is the share of daily kWh in each half-hour, taken from history up to the training cut-off.

**Which tariff applies when.** The `tariff_applied` and `is_estimated_tariff` columns in `fact_daily_energy.csv` say which tariff priced each row.

| Rows | `tariff_applied` | `is_estimated_tariff` |
|---|---|---|
| Std households, all dates | Std flat rate | False |
| ToU households, before 2013 | Flat rate (before dToU trial) | False |
| ToU households, 2013 | dToU published 2013 | False |
| ToU households, 2014 onwards | dToU estimate (2013 schedule projected) | **True** |

The published schedule ends on 31 Dec 2013. Later dates reuse the 2013 band for the same calendar date and half-hour; for example, 2014-06-12 18:00 takes the band of 2013-06-12 18:00. These rows are flagged as estimates. This covers the Jan–Feb 2014 actuals, the Jan–Feb 2014 part of the backtest, and the whole forecast.

**Known limitations.**
- The pre-2013 flat rate for ToU households is an assumption. They joined the dToU tariff when the trial started.
- The forecast uses typical half-hourly shapes, so it doesn't model how households cut usage in response to specific High events.

## Outputs (star schema)

| File | Grain | Notes |
|---|---|---|
| `dim_household.csv` | LCLid | Tariff group (`stdorToU`), Acorn group, first/last date, `in_forecast` flag |
| `dim_tariff_rate.csv` | tariff_category × band | The four rates from `tariffs.xlsx` |
| `dim_tou_schedule.csv` | half-hour | dToU band and rate for 2013 to Feb 2015. `is_estimate` and `schedule_source` mark the projected dates (2014 onwards). |
| `dim_date.csv` | date | Year, month, `year_month`, weekday, `day_type`, `is_bank_holiday` |
| `fact_daily_energy.csv` | LCLid × date × scenario | `scenario` = Actual / Backtest / Forecast. `kwh`, plus `high_kwh`, `normal_kwh` and `low_kwh` (blank unless dToU applies). `cost_gbp`, `tariff_applied`, `is_estimated_tariff`. |
| `backtest_accuracy.csv` | LCLid | Backtest actual vs forecast kWh and cost, WAPE, bias |

Backtest rows are kept only on days that also have an actual reading, so Actual and Backtest totals compare like for like.

**Power BI relationships.**
- `dim_household[LCLid]` → `fact_daily_energy[LCLid]`, one to many.
- `dim_date[date]` → `fact_daily_energy[date]`, one to many.
- `dim_date[date]` → `dim_tou_schedule[date]`, one to many. Use this for schedule heatmaps.
- `dim_tariff_rate[band]` → `dim_tou_schedule[band]`, one to many.

Filter or slice the fact table on `scenario`. Slice on `is_estimated_tariff` to separate published-tariff spend from estimated spend.

## Backtest results (Dec 2013 – Feb 2014, 5,134 households)

| Metric | Value |
|---|---|
| Daily WAPE | 27.5% |
| Monthly WAPE (household × month) | 17.9% |
| Overall kWh bias | +5.0% |
| Forecast spend vs actual (all households) | £780k vs £742k |
| Forecast spend vs actual (dToU households) | £153k vs £145k |
| Share of dToU kWh in High periods, forecast vs actual | 7.3% vs 7.2% |
| Share of dToU kWh in Low periods, forecast vs actual | 13.8% vs 14.1% |

**Limitation.** The model doesn't use weather. Unusual months carry into the forecast: for example, the very cold March 2013 pushes up the March 2014 forecast. Adding weather (`weather_daily_darksky.csv`) is a natural next step.
