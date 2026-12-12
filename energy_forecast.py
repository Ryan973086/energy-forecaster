"""Forecast household electricity spend for the London smart meter dataset.

Method (deliberately simple, no ML):
  1. Seasonal profile: each household's mean daily kWh by calendar month x day type.
  2. Level factor: recent 8 weeks of actuals / what the profile expected for those
     weeks, so the forecast follows any recent change in usage.
  3. Forecast daily kWh = profile x level factor.
Spend uses the real Low Carbon London tariffs in data/tariffs.xlsx:
  - Std households: flat 14.228 p/kWh.
  - ToU households: dynamic ToU (dToU) High / Normal / Low rates on the half-hourly
    2013 schedule. Their daily kWh is spread over the 48 half-hours (actual readings,
    or the household's typical shape for forecasts) and priced by that date's bands.
    The schedule only covers 2013, so later dates reuse the 2013 schedule for the same
    calendar date and are flagged as estimates. Before 2013 they paid the flat rate.

Outputs a Power BI-ready star schema of CSVs in ./output.
Run: python energy_forecast.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "archive"
HHBLOCK_DIR = DATA_DIR / "hhblock_dataset" / "hhblock_dataset"
TARIFF_FILE = ROOT / "data" / "tariffs.xlsx"
OUTPUT_DIR = ROOT / "output"

CALENDAR_START = pd.Timestamp("2011-11-01")
CALENDAR_END = pd.Timestamp("2015-02-28")
BACKTEST_TRAIN_END = pd.Timestamp("2013-11-30")
BACKTEST_END = pd.Timestamp("2014-02-28")
FORECAST_TRAIN_END = pd.Timestamp("2014-02-28")
FORECAST_END = pd.Timestamp("2015-02-28")

MIN_READINGS_PER_DAY = 46       # drop days with more than 2 missing half-hours
ACTIVE_WINDOW_DAYS = 28         # household must have data this close to train end
LEVEL_WINDOW_DAYS = 56          # recent window used for the level factor
LEVEL_CLIP = (0.5, 2.0)
MIN_COHORT_HOUSEHOLDS = 30      # smaller Acorn groups use the overall seasonal index

# The published dToU schedule covers 2013 only (the trial year)
DTOU_START = pd.Timestamp("2013-01-01")
DTOU_END = pd.Timestamp("2013-12-31")
BANDS = ["High", "Normal", "Low"]
HH_COLS = [f"hh_{i}" for i in range(48)]  # hh_0 = 00:00-00:30

# England & Wales bank holidays. The supplied uk_bank_holidays.csv has several
# day/month swaps (e.g. 2012-07-05 for 2012-05-07) and stops at 2014.
BANK_HOLIDAYS = pd.to_datetime([
    "2011-12-26", "2011-12-27",
    "2012-01-02", "2012-04-06", "2012-04-09", "2012-05-07", "2012-06-04",
    "2012-06-05", "2012-08-27", "2012-12-25", "2012-12-26",
    "2013-01-01", "2013-03-29", "2013-04-01", "2013-05-06", "2013-05-27",
    "2013-08-26", "2013-12-25", "2013-12-26",
    "2014-01-01", "2014-04-18", "2014-04-21", "2014-05-05", "2014-05-26",
    "2014-08-25", "2014-12-25", "2014-12-26",
    "2015-01-01",
])


def load_daily():
    """Daily kWh per household, keeping only (near-)complete days."""
    daily = pd.read_csv(
        DATA_DIR / "daily_dataset.csv",
        usecols=["LCLid", "day", "energy_sum", "energy_count"],
        dtype={"LCLid": "string"},
        parse_dates=["day"],
    )
    daily = daily.dropna(subset=["energy_sum"])
    daily = daily[daily["energy_count"] >= MIN_READINGS_PER_DAY]
    # Scale days with a missing reading or two up to a full 48 half-hours
    daily["kwh"] = daily["energy_sum"] * 48 / daily["energy_count"].clip(upper=48)
    daily = daily.rename(columns={"day": "date"})[["LCLid", "date", "kwh"]]
    return daily.drop_duplicates(["LCLid", "date"]).reset_index(drop=True)


def load_households():
    households = pd.read_csv(DATA_DIR / "informations_households.csv", dtype="string")
    households = households.rename(columns={"file": "block"})
    return households.sort_values("LCLid").reset_index(drop=True)


def build_calendar():
    dates = pd.date_range(CALENDAR_START, CALENDAR_END, freq="D")
    is_bank_holiday = dates.isin(BANK_HOLIDAYS)
    return pd.DataFrame({
        "date": dates,
        "year": dates.year,
        "month": dates.month,
        "month_name": dates.strftime("%b"),
        "year_month": dates.strftime("%Y-%m"),
        "weekday_name": dates.day_name(),
        "is_bank_holiday": is_bank_holiday,
        "day_type": np.where((dates.dayofweek >= 5) | is_bank_holiday, "Weekend/Holiday", "Weekday"),
    })


def load_tariffs():
    """Real Low Carbon London tariffs: rates (p/kWh) and the 2013 half-hourly dToU schedule."""
    rates = pd.read_excel(TARIFF_FILE, sheet_name="TariffRates").rename(columns={
        "Tariff_Category": "tariff_category",
        "ToU_TariffSubCategory": "band",
        "Tariff_p/kWh": "rate_p_per_kwh",
    })
    # Some labels in the workbook carry trailing spaces (e.g. "ToU ")
    rates["tariff_category"] = rates["tariff_category"].str.strip()
    rates["band"] = rates["band"].str.strip().fillna("Flat")
    schedule = pd.read_excel(TARIFF_FILE, sheet_name="TariffDateTime")
    schedule = schedule.rename(columns={"TariffDateTime": "datetime", "Tariff": "band"})
    schedule["band"] = schedule["band"].str.strip()
    return rates, schedule


def build_tou_schedule(schedule, rates):
    """Half-hourly dToU band from 2013 to the calendar end.

    Dates after 2013 reuse the band for the same month, day and half-hour in 2013
    and are flagged as estimates.
    """
    source = schedule.assign(
        month_day=schedule["datetime"].dt.strftime("%m-%d"),
        half_hour=schedule["datetime"].dt.hour * 2 + schedule["datetime"].dt.minute // 30,
    )
    grid = pd.DataFrame({"date": pd.date_range(DTOU_START, CALENDAR_END, freq="D")})
    grid = grid.merge(pd.DataFrame({"half_hour": range(48)}), how="cross")
    grid["month_day"] = grid["date"].dt.strftime("%m-%d")
    grid = grid.merge(source[["month_day", "half_hour", "band"]], how="left", on=["month_day", "half_hour"])
    if grid["band"].isna().any():
        raise ValueError("dToU schedule is missing half-hours")

    grid["datetime"] = grid["date"] + pd.to_timedelta(grid["half_hour"] * 30, unit="min")
    grid["time"] = grid["datetime"].dt.strftime("%H:%M")
    tou_rates = rates[rates["tariff_category"] == "ToU"].set_index("band")["rate_p_per_kwh"]
    grid["rate_p_per_kwh"] = grid["band"].map(tou_rates)
    grid["is_estimate"] = grid["date"] > DTOU_END
    grid["schedule_source"] = np.where(
        grid["is_estimate"], "Estimate (2013 schedule projected)", "Published 2013 schedule"
    )
    return grid[["datetime", "date", "half_hour", "time", "band", "rate_p_per_kwh", "is_estimate", "schedule_source"]]


def load_tou_half_hourly(households):
    """Half-hourly kWh (hh_0..hh_47 per day) for ToU households."""
    tou = households.loc[households["stdorToU"] == "ToU", ["LCLid", "block"]]
    frames = []
    for block in sorted(tou["block"].unique()):
        hh = pd.read_csv(
            HHBLOCK_DIR / f"{block}.csv",
            dtype={"LCLid": "string", **dict.fromkeys(HH_COLS, "float32")},
            parse_dates=["day"],
        )
        frames.append(hh[hh["LCLid"].isin(tou["LCLid"])])
    hh = pd.concat(frames, ignore_index=True).rename(columns={"day": "date"})
    return hh.drop_duplicates(["LCLid", "date"])


def half_hour_shapes(tou_hh, calendar, train_end):
    """Share of daily kWh in each half-hour by household x month x day type.

    Returns the lookup tables, finest first (falling back to the household's overall
    shape), plus the shape of all ToU households as a final fallback.
    """
    hist = tou_hh[tou_hh["date"] <= train_end].merge(calendar[["date", "month", "day_type"]], on="date")
    tables = []
    for keys in (["LCLid", "month", "day_type"], ["LCLid"]):
        sums = hist.groupby(keys)[HH_COLS].sum()
        tables.append((keys, sums.div(sums.sum(axis=1), axis=0).dropna()))
    overall = hist[HH_COLS].sum()
    return tables, (overall / overall.sum()).to_numpy()


def lookup_shapes(rows, tables, overall):
    shapes = np.full((len(rows), 48), np.nan)
    for keys, table in tables:
        todo = np.isnan(shapes[:, 0])
        wanted = rows.loc[todo, keys]
        index = pd.MultiIndex.from_frame(wanted) if len(keys) > 1 else pd.Index(wanted[keys[0]])
        pos = table.index.get_indexer(index)
        shapes[np.flatnonzero(todo)[pos >= 0]] = table.to_numpy()[pos[pos >= 0]]
    shapes[np.isnan(shapes[:, 0])] = overall
    return shapes


def split_tou_bands(frame, households, calendar, tou_schedule, tou_hh, train_end=None):
    """Add High / Normal / Low kWh and the tariff applied to a daily kWh frame.

    dToU applies to ToU households from 2013. Each day's kWh is spread over the 48
    half-hours and summed by that date's band. For actuals (train_end=None) the day's
    own half-hourly readings give the spread; otherwise, and as a fallback, the
    household's typical shape from history up to train_end does.
    """
    frame = (
        frame.merge(households[["LCLid", "stdorToU"]], on="LCLid")
        .merge(calendar[["date", "month", "day_type"]], on="date")
    )
    is_tou = frame["stdorToU"].eq("ToU").to_numpy()
    dtou = is_tou & (frame["date"] >= DTOU_START).to_numpy()
    rows = frame.loc[dtou, ["LCLid", "date", "month", "day_type"]].reset_index(drop=True)

    spread = np.full((len(rows), 48), np.nan)
    if train_end is None:
        day = rows[["LCLid", "date"]].merge(tou_hh, how="left", on=["LCLid", "date"])[HH_COLS].to_numpy(float)
        totals = np.nansum(day, axis=1)
        known = totals > 0
        spread[known] = np.nan_to_num(day[known]) / totals[known, None]
    missing = np.isnan(spread[:, 0])
    tables, overall = half_hour_shapes(tou_hh, calendar, train_end or CALENDAR_END)
    spread[missing] = lookup_shapes(rows[missing].reset_index(drop=True), tables, overall)

    bands = tou_schedule.pivot(index="date", columns="half_hour", values="band")
    day_bands = bands.to_numpy()[bands.index.get_indexer(rows["date"])]
    kwh = frame.loc[dtou, "kwh"].to_numpy()
    for band in BANDS:
        column = f"{band.lower()}_kwh"
        frame[column] = np.nan
        frame.loc[dtou, column] = kwh * (spread * (day_bands == band)).sum(axis=1)

    after_trial = (frame["date"] > DTOU_END).to_numpy()
    frame["tariff_applied"] = np.select(
        [~is_tou, ~dtou, ~after_trial],
        ["Std flat rate", "Flat rate (before dToU trial)", "dToU published 2013"],
        "dToU estimate (2013 schedule projected)",
    )
    frame["is_estimated_tariff"] = dtou & after_trial
    return frame[["LCLid", "date", "kwh"] + [f"{b.lower()}_kwh" for b in BANDS]
                 + ["tariff_applied", "is_estimated_tariff"]]


def seasonal_index(hist):
    """Monthly index (month mean / average month) per Acorn group, used to fill gaps."""
    overall = hist.groupby("month")["kwh"].mean()
    overall = overall / overall.mean()

    monthly = hist.groupby(["Acorn_grouped", "month"])["kwh"].mean()
    cohort = monthly / monthly.groupby(level="Acorn_grouped").transform("mean")
    cohort_size = hist.groupby("Acorn_grouped")["LCLid"].nunique()

    groups = hist["Acorn_grouped"].unique()
    index = pd.MultiIndex.from_product([groups, range(1, 13)], names=["Acorn_grouped", "month"])
    result = cohort.reindex(index).rename("seasonal_index").reset_index()
    small = result["Acorn_grouped"].map(cohort_size) < MIN_COHORT_HOUSEHOLDS
    result.loc[small, "seasonal_index"] = np.nan
    result["seasonal_index"] = result["seasonal_index"].fillna(result["month"].map(overall))
    return result


def forecast(daily, calendar, households, train_end, horizon_end):
    """Daily kWh forecast for (train_end, horizon_end] for households active at train_end."""
    hist = daily[daily["date"] <= train_end]
    active_from = train_end - pd.Timedelta(days=ACTIVE_WINDOW_DAYS)
    active = hist.loc[hist["date"] > active_from, "LCLid"].unique()

    hist = (
        hist[hist["LCLid"].isin(active)]
        .merge(calendar[["date", "month", "day_type"]], on="date")
        .merge(households[["LCLid", "Acorn_grouped"]], on="LCLid")
    )
    index = seasonal_index(hist)
    hist = hist.merge(index, on=["Acorn_grouped", "month"])

    profile = hist.groupby(["LCLid", "month", "day_type"], as_index=False)["kwh"].mean()
    profile = profile.rename(columns={"kwh": "profile_kwh"})
    hist["deseasonalised_kwh"] = hist["kwh"] / hist["seasonal_index"]
    base_by_type = hist.groupby(["LCLid", "day_type"], as_index=False)["deseasonalised_kwh"].mean()
    base_by_type = base_by_type.rename(columns={"deseasonalised_kwh": "base_kwh"})
    base_overall = hist.groupby("LCLid", as_index=False)["deseasonalised_kwh"].mean()
    base_overall = base_overall.rename(columns={"deseasonalised_kwh": "base_overall_kwh"})

    def expected_kwh(frame):
        # Household profile where it exists, otherwise household base level x seasonal index
        frame = (
            frame[["LCLid", "month", "day_type", "seasonal_index"]]
            .merge(profile, how="left", on=["LCLid", "month", "day_type"])
            .merge(base_by_type, how="left", on=["LCLid", "day_type"])
            .merge(base_overall, how="left", on="LCLid")
        )
        fallback = frame["base_kwh"].fillna(frame["base_overall_kwh"]) * frame["seasonal_index"]
        return frame["profile_kwh"].fillna(fallback).to_numpy()

    recent = hist[hist["date"] > train_end - pd.Timedelta(days=LEVEL_WINDOW_DAYS)].copy()
    recent["expected_kwh"] = expected_kwh(recent)
    level = recent.groupby("LCLid")[["kwh", "expected_kwh"]].sum()
    level = (level["kwh"] / level["expected_kwh"]).replace([np.inf, -np.inf], np.nan)
    level = level.fillna(1.0).clip(*LEVEL_CLIP).rename("level_factor").reset_index()

    horizon = calendar.loc[
        (calendar["date"] > train_end) & (calendar["date"] <= horizon_end),
        ["date", "month", "day_type"],
    ]
    grid = (
        pd.DataFrame({"LCLid": active})
        .merge(horizon, how="cross")
        .merge(households[["LCLid", "Acorn_grouped"]], on="LCLid")
        .merge(index, how="left", on=["Acorn_grouped", "month"])
        .merge(level, on="LCLid")
    )
    grid["kwh"] = expected_kwh(grid) * grid["level_factor"]
    return grid[["LCLid", "date", "kwh"]]


def add_costs(frame, rates):
    """cost_gbp: dToU band kWh x band rates, or total kWh x the flat Std rate."""
    rate = rates.set_index(["tariff_category", "band"])["rate_p_per_kwh"]
    dtou = frame["tariff_applied"].str.startswith("dToU")
    dtou_pence = sum(frame[f"{b.lower()}_kwh"] * rate[("ToU", b)] for b in BANDS)
    flat_pence = frame["kwh"] * rate[("Std", "Flat")]
    frame["cost_gbp"] = np.where(dtou, dtou_pence, flat_pence) / 100
    return frame


def backtest_accuracy(backtest, actual):
    """Compare backtest forecast with actuals (both already costed) on days where both exist."""
    matched = backtest.merge(actual, on=["LCLid", "date"], suffixes=("_forecast", "_actual"))
    for kind in ("forecast", "actual"):
        matched[f"{kind}_cost_gbp"] = matched[f"cost_gbp_{kind}"]
    matched["abs_error_kwh"] = (matched["kwh_forecast"] - matched["kwh_actual"]).abs()

    per_household = matched.groupby("LCLid").agg(
        days=("date", "size"),
        actual_kwh=("kwh_actual", "sum"),
        forecast_kwh=("kwh_forecast", "sum"),
        abs_error_kwh=("abs_error_kwh", "sum"),
        actual_cost_gbp=("actual_cost_gbp", "sum"),
        forecast_cost_gbp=("forecast_cost_gbp", "sum"),
    )
    per_household["wape"] = per_household["abs_error_kwh"] / per_household["actual_kwh"]
    per_household["bias_pct"] = per_household["forecast_kwh"] / per_household["actual_kwh"] - 1
    per_household = per_household.drop(columns="abs_error_kwh").replace([np.inf, -np.inf], np.nan)

    monthly = matched.groupby(["LCLid", matched["date"].dt.to_period("M")])[["kwh_forecast", "kwh_actual"]].sum()
    summary = {
        "households": matched["LCLid"].nunique(),
        "daily WAPE": matched["abs_error_kwh"].sum() / matched["kwh_actual"].sum(),
        "monthly WAPE": (monthly["kwh_forecast"] - monthly["kwh_actual"]).abs().sum() / monthly["kwh_actual"].sum(),
        "bias": matched["kwh_forecast"].sum() / matched["kwh_actual"].sum() - 1,
        "MAE kWh/day": matched["abs_error_kwh"].mean(),
        "actual cost GBP": matched["actual_cost_gbp"].sum(),
        "forecast cost GBP": matched["forecast_cost_gbp"].sum(),
    }
    dtou = matched["high_kwh_actual"].notna()
    for kind in ("actual", "forecast"):
        summary[f"dToU cost GBP, {kind}"] = matched.loc[dtou, f"{kind}_cost_gbp"].sum()
    for band in ("high", "low"):
        for kind in ("actual", "forecast"):
            summary[f"dToU {band} share, {kind}"] = (
                matched.loc[dtou, f"{band}_kwh_{kind}"].sum() / matched.loc[dtou, f"kwh_{kind}"].sum()
            )
    backtest_cols = list(backtest.columns)
    matched_backtest = matched.rename(columns={f"{c}_forecast": c for c in backtest_cols})[backtest_cols]
    return matched_backtest, per_household.reset_index(), summary


def sanity_checks(daily, final_forecast):
    print("\nSanity checks")
    print(f"  NaN forecast kWh: {final_forecast['kwh'].isna().sum()}")
    print(f"  Negative forecast kWh: {(final_forecast['kwh'] < 0).sum()}")
    days = final_forecast.groupby("LCLid").size()
    print(f"  Forecast days per household: min {days.min()}, max {days.max()}")

    ids = final_forecast["LCLid"].unique()
    last_year = daily[
        daily["LCLid"].isin(ids) & (daily["date"] > FORECAST_TRAIN_END - pd.DateOffset(years=1))
    ]
    actual_mean = last_year["kwh"].mean()
    forecast_mean = final_forecast["kwh"].mean()
    print(f"  Mean daily kWh, actual Mar13-Feb14: {actual_mean:.2f}")
    print(f"  Mean daily kWh, forecast Mar14-Feb15: {forecast_mean:.2f} ({forecast_mean / actual_mean - 1:+.1%})")


def spot_check(fact, lclid):
    rows = fact[fact["LCLid"] == lclid]
    table = rows.pivot_table(
        index=rows["date"].dt.strftime("%Y-%m"), columns="scenario", values="kwh", aggfunc="sum"
    )
    print(f"\nSpot check {lclid}: monthly kWh")
    print(table.round(1).fillna("").to_string())


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    daily = load_daily()
    households = load_households()
    calendar = build_calendar()
    rates, schedule = load_tariffs()
    tou_schedule = build_tou_schedule(schedule, rates)
    print(f"  {len(daily):,} clean household-days for {daily['LCLid'].nunique():,} households")
    print("  Tariff rates (p/kWh): " + ", ".join(
        f"{r.tariff_category} {r.band} {r.rate_p_per_kwh}" for r in rates.itertuples()
    ))
    print("Loading half-hourly data for ToU households...")
    tou_hh = load_tou_half_hourly(households)

    def split_and_cost(frame, train_end=None):
        split = split_tou_bands(frame, households, calendar, tou_schedule, tou_hh, train_end)
        return add_costs(split, rates)

    actual = split_and_cost(daily)

    print("Backtest: train to 2013-11-30, forecast Dec 2013 - Feb 2014...")
    backtest = split_and_cost(forecast(daily, calendar, households, BACKTEST_TRAIN_END, BACKTEST_END),
                              BACKTEST_TRAIN_END)
    backtest, accuracy, summary = backtest_accuracy(backtest, actual)
    for name, value in summary.items():
        if "WAPE" in name or name == "bias" or "share" in name:
            print(f"  {name}: {value:.1%}")
        elif "GBP" in name:
            print(f"  {name}: {value:,.0f}")
        else:
            print(f"  {name}: {value:,.2f}" if isinstance(value, float) else f"  {name}: {value:,}")

    print("Forecast: train to 2014-02-28, forecast Mar 2014 - Feb 2015...")
    final_forecast = forecast(daily, calendar, households, FORECAST_TRAIN_END, FORECAST_END)
    print(f"  {final_forecast['LCLid'].nunique():,} households forecast")
    sanity_checks(daily, final_forecast)
    final_forecast = split_and_cost(final_forecast, FORECAST_TRAIN_END)

    fact = pd.concat([
        actual.assign(scenario="Actual"),
        backtest.assign(scenario="Backtest"),
        final_forecast.assign(scenario="Forecast"),
    ], ignore_index=True)
    value_cols = ["kwh", "high_kwh", "normal_kwh", "low_kwh", "cost_gbp"]
    fact = fact[["LCLid", "date", "scenario"] + value_cols + ["tariff_applied", "is_estimated_tariff"]]
    fact = fact.round(dict.fromkeys(value_cols, 4))
    print("\nCost by tariff applied (GBP):")
    print(fact.pivot_table(index="tariff_applied", columns="scenario", values="cost_gbp", aggfunc="sum")
          .round(0).fillna(0).to_string())

    spot_id = "MAC000002" if "MAC000002" in set(final_forecast["LCLid"]) else final_forecast["LCLid"].iloc[0]
    spot_check(fact, spot_id)

    span = daily.groupby("LCLid")["date"].agg(first_date="min", last_date="max").reset_index()
    dim_household = households.merge(span, how="left", on="LCLid")
    dim_household["in_forecast"] = dim_household["LCLid"].isin(final_forecast["LCLid"])

    outputs = {
        "dim_household.csv": dim_household,
        "dim_tariff_rate.csv": rates,
        "dim_tou_schedule.csv": tou_schedule,
        "dim_date.csv": calendar,
        "fact_daily_energy.csv": fact,
        "backtest_accuracy.csv": accuracy.round(4),
    }
    print("\nWriting outputs...")
    for name, frame in outputs.items():
        date_format = "%Y-%m-%d %H:%M" if name == "dim_tou_schedule.csv" else "%Y-%m-%d"
        frame.to_csv(OUTPUT_DIR / name, index=False, date_format=date_format)
        print(f"  {name}: {len(frame):,} rows")
    print("\nRows by scenario:")
    print(fact["scenario"].value_counts().to_string())


if __name__ == "__main__":
    main()
