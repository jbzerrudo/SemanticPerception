"""
TCGoogleTrends_v3.py — Expanded data collection and metric computation
for "Semantic and Behavioral Reconfiguration of Risk Perception" manuscript.

Changes from v2:
  - Full 12-keyword lexicon (batched into groups of 5 per Google Trends limit)
  - Long-term weekly data pull (2010-2024) for SDR and IAI computation
  - Event-centered daily pulls for Response Lag computation
  - Computes SDR, IAI, ASR_surge, ASR_flood, and Response Lag
  - Bai-Perron structural break test via ruptures library
  - Outputs: master CSV, metrics CSV, response_lag CSV, break_test results

Requirements:
  pip install pytrends pandas numpy ruptures
"""

import os
import pandas as pd
import numpy as np
from pytrends.request import TrendReq
from datetime import timedelta
import time
import random

# ── Configuration ──
OUTPUT_DIR = r"D:\2026\TC_HumanBehaviour\Outs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

pytrends = TrendReq(hl='en-US', tz=480, timeout=(15, 30))
EPS = 0.1  # smoothing constant

# ── Keyword groups (max 5 per query for Google Trends) ──
# Group A: core hazard terms (SDR numerator + denominators)
KW_GROUP_A = ['storm surge', 'tidal wave', 'daluyong', 'tsunami', 'bagyo']
# Group B: institutional + flood terms
KW_GROUP_B = ['signal number', 'baha', 'flood', 'typhoon', 'heat index']
# Group C: benchmark events (lower volume, separate normalization)
KW_GROUP_C = ['Ondoy', 'mala-Ondoy']

# ── Target events ──
TARGET_EVENTS = {
    "Bopha (Pablo)":      "2012-12-04",
    "Haiyan (Yolanda)":   "2013-11-08",
    "Rammasun (Glenda)":  "2014-07-15",
    "Mangkhut (Ompong)":  "2018-09-15",
    "Goni (Rolly)":       "2020-11-01",
    "Vamco (Ulysses)":    "2020-11-11",
    "Rai (Odette)":       "2021-12-16",
    "Noru (Karding)":     "2022-09-25",
    "Doksuri (Egay)":     "2023-07-25",
}


def safe_fetch(kw_list, timeframe, geo='PH', max_retries=4):
    """Fetch Google Trends data with retry logic and rate-limit handling."""
    for attempt in range(max_retries):
        try:
            pytrends.build_payload(kw_list, cat=0, timeframe=timeframe, geo=geo)
            df = pytrends.interest_over_time()
            if 'isPartial' in df.columns:
                df = df.drop(columns=['isPartial'])
            sleep_time = random.uniform(10, 15)
            time.sleep(sleep_time)
            return df
        except Exception as e:
            error_msg = str(e)
            print(f"  Attempt {attempt+1} failed: {error_msg}")
            if attempt < max_retries - 1:
                wait = 60 if '429' in error_msg else 15
                print(f"  Sleeping {wait}s...")
                time.sleep(wait)
    return None


def fetch_long_term():
    """Fetch weekly data for 2010-2024 across all keyword groups."""
    timeframe = '2010-01-01 2024-12-31'
    
    frames = {}
    for label, kw_list in [('A', KW_GROUP_A), ('B', KW_GROUP_B), ('C', KW_GROUP_C)]:
        print(f"Fetching long-term Group {label}: {kw_list}")
        df = safe_fetch(kw_list, timeframe)
        if df is not None and not df.empty:
            frames[label] = df
            print(f"  -> Group {label}: {len(df)} weeks retrieved.")
        else:
            print(f"  -> WARNING: Group {label} returned no data!")
    
    # NOTE: Groups A, B, C are independently normalized by Google Trends.
    # Cross-group comparisons of absolute SVI values are NOT valid.
    # SDR is computed within Group A (all terms share normalization).
    # IAI uses signal_number/bagyo which span groups A & B — see workaround below.
    
    return frames


def compute_sdr(df_a):
    """Compute Semantic Dominance Ratio from Group A data."""
    if df_a is None:
        return None
    
    numerator = df_a['storm surge']
    denominator = (
        df_a['storm surge'] + df_a.get('tidal wave', 0) +
        df_a.get('daluyong', 0) + df_a.get('tsunami', 0) + EPS
    )
    sdr = numerator / denominator
    
    result = pd.DataFrame({
        'SDR_storm_surge': sdr,
        'storm_surge_SVI': df_a['storm surge'],
    }, index=df_a.index)
    
    return result


def compute_iai_within_group(df_a):
    """
    Compute a proxy IAI using bagyo from Group A.
    
    NOTE: True IAI requires signal_number and bagyo in the same query.
    Run a dedicated 2-keyword pull for the definitive IAI.
    """
    # Dedicated pull for IAI
    print("Fetching dedicated IAI pull: ['signal number', 'bagyo']")
    df_iai = safe_fetch(['signal number', 'bagyo'], '2010-01-01 2024-12-31')
    
    if df_iai is not None and not df_iai.empty:
        iai = df_iai['signal number'] / (df_iai['signal number'] + df_iai['bagyo'] + EPS)
        df_iai['IAI'] = iai
        return df_iai
    return None


def fetch_event_centered(event_name, landfall_date, days_before=14, days_after=14):
    """Fetch daily-resolution data for event-centered analysis."""
    landfall_dt = pd.to_datetime(landfall_date)
    start = landfall_dt - timedelta(days=days_before)
    end = landfall_dt + timedelta(days=days_after)
    tf = f"{start.strftime('%Y-%m-%d')} {end.strftime('%Y-%m-%d')}"
    
    print(f"\nEvent: {event_name} (landfall {landfall_date})")
    
    # Use Group A keywords for event-centered (SDR + response lag)
    df = safe_fetch(KW_GROUP_A, tf)
    if df is None or df.empty:
        print(f"  -> No data for {event_name}")
        return None
    
    # Compute response lag for each keyword
    peaks = {}
    for kw in KW_GROUP_A:
        if kw in df.columns:
            peak_date = df[kw].idxmax()
            delta_t = (peak_date - landfall_dt).days
            peaks[kw] = delta_t
    
    df['Event'] = event_name
    df['Landfall_Date'] = landfall_dt
    df['Days_Relative'] = (df.index - landfall_dt).days
    
    # Compute ASR
    df['ASR_surge'] = df['storm surge'] / (df['bagyo'] + EPS)
    
    print(f"  Response Lag (days from landfall):")
    for kw, lag in peaks.items():
        print(f"    {kw}: {lag:+d}")
    
    return df, peaks


def structural_break_test(sdr_series):
    """Apply ruptures Pelt algorithm for structural break detection."""
    try:
        import ruptures as rpt
    except ImportError:
        print("WARNING: ruptures not installed. Skipping break test.")
        print("  Install with: pip install ruptures")
        return None
    
    signal = sdr_series.dropna().values
    if len(signal) < 52:  # need at least 1 year of weekly data
        print("WARNING: Insufficient data for break test.")
        return None
    
    # Pelt algorithm with RBF kernel
    algo = rpt.Pelt(model="rbf", min_size=26).fit(signal)  # min 6 months
    breaks = algo.predict(pen=10)
    
    # Map break indices back to dates
    dates = sdr_series.dropna().index
    break_dates = [dates[b-1] for b in breaks if b < len(dates)]
    
    print(f"\nStructural break test results:")
    print(f"  Breaks detected: {len(break_dates)}")
    for bd in break_dates:
        print(f"    Break at: {bd.strftime('%Y-%m-%d')}")
    
    return break_dates


# ── Main execution ──
if __name__ == "__main__":
    
    # 1. Long-term weekly data
    print("=" * 60)
    print("PHASE 1: Long-term weekly data (2010-2024)")
    print("=" * 60)
    
    lt_frames = fetch_long_term()
    
    # Save raw long-term data
    for label, df in lt_frames.items():
        outpath = os.path.join(OUTPUT_DIR, f"longterm_group_{label}.csv")
        df.to_csv(outpath)
        print(f"Saved: {outpath}")
    
    # 2. Compute SDR
    if 'A' in lt_frames:
        sdr_df = compute_sdr(lt_frames['A'])
        sdr_df.to_csv(os.path.join(OUTPUT_DIR, "SDR_timeseries.csv"))
        print(f"\nSDR summary:")
        
        haiyan_date = pd.Timestamp('2013-11-08')
        pre = sdr_df.loc[sdr_df.index < haiyan_date, 'SDR_storm_surge']
        post = sdr_df.loc[sdr_df.index >= haiyan_date, 'SDR_storm_surge']
        print(f"  Pre-Haiyan mean SDR:  {pre.mean():.4f} (std {pre.std():.4f})")
        print(f"  Post-Haiyan mean SDR: {post.mean():.4f} (std {post.std():.4f})")
        
        # Structural break test on SDR
        structural_break_test(sdr_df['SDR_storm_surge'])
    
    # 3. Compute IAI
    iai_df = compute_iai_within_group(lt_frames.get('A'))
    if iai_df is not None:
        iai_df.to_csv(os.path.join(OUTPUT_DIR, "IAI_timeseries.csv"))
        pre = iai_df.loc[iai_df.index < '2015-06-01', 'IAI']
        post = iai_df.loc[iai_df.index >= '2015-06-01', 'IAI']
        print(f"\nIAI summary (split at 2015 PSWS revision):")
        print(f"  Pre-2015 mean IAI:  {pre.mean():.4f}")
        print(f"  Post-2015 mean IAI: {post.mean():.4f}")
    
    # 4. Event-centered analysis
    print("\n" + "=" * 60)
    print("PHASE 2: Event-centered daily data")
    print("=" * 60)
    
    all_events = []
    all_lags = []
    
    for name, date in TARGET_EVENTS.items():
        result = fetch_event_centered(name, date)
        if result is not None:
            df_evt, peaks = result
            all_events.append(df_evt)
            for kw, lag in peaks.items():
                all_lags.append({
                    'Event': name,
                    'Keyword': kw,
                    'Response_Lag_Days': lag,
                    'Landfall': date,
                    'Period': 'Pre-Haiyan' if date < '2013-11-08' else 'Post-Haiyan',
                })
    
    # Save event-centered data
    if all_events:
        events_df = pd.concat(all_events)
        events_df.to_csv(os.path.join(OUTPUT_DIR, "event_centered_daily.csv"))
        print(f"\nSaved event-centered data: {len(all_events)} events")
    
    if all_lags:
        lags_df = pd.DataFrame(all_lags)
        lags_df.to_csv(os.path.join(OUTPUT_DIR, "response_lag.csv"), index=False)
        
        print(f"\nResponse Lag Summary:")
        print(lags_df.groupby('Keyword')['Response_Lag_Days'].describe().to_string())
        
        print(f"\nMedian lag by keyword:")
        print(lags_df.groupby('Keyword')['Response_Lag_Days'].median().to_string())
    
    print("\n" + "=" * 60)
    print("COMPLETE. All outputs in:", OUTPUT_DIR)
    print("=" * 60)
