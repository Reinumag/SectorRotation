"""Shared data-fetching and caching functions for sector rotation analysis."""

import datetime
import io
import os
import time

import pandas as pd
import requests
import yfinance as yf


def _cache_dir(cache_dir, reference_date):
    d = os.path.join(cache_dir, reference_date)
    os.makedirs(d, exist_ok=True)
    return d


def _fetch_ticker_prices(tickers, reference_date, end_date, batch_size=20, batch_delay=2):
    """Download daily close prices for a list of tickers. Returns dict of Series."""
    end = end_date or (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
    result = {}
    n_batches = max(1, (len(tickers) - 1) // batch_size + 1)

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        batch_num = i // batch_size + 1
        print(f'\rPrices: batch {batch_num}/{n_batches} ({batch[0]}..{batch[-1]})', end='  ')

        try:
            data = yf.download(
                ' '.join(batch), start=reference_date, end=end,
                progress=False, group_by='ticker'
            )
            for t in batch:
                try:
                    if len(batch) == 1:
                        series = data['Close'].dropna()
                    else:
                        series = data[(t, 'Close')].dropna()
                    if len(series) >= 2:
                        result[t] = series
                except Exception:
                    pass
        except Exception:
            pass

        if i + batch_size < len(tickers):
            time.sleep(batch_delay)

    return result


def fetch_constituents(cache_dir='cached_data', use_cached=True):
    """Fetch S&P 500 tickers + GICS sectors from Wikipedia."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, 'constituents.csv')

    if use_cached and os.path.exists(cache_file):
        print('Constituents: loaded from cache')
        return pd.read_csv(cache_file)

    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    headers = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36'}
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    sp500 = tables[0][['Symbol', 'GICS Sector']].copy()
    sp500.columns = ['ticker', 'sector']
    sp500['ticker'] = sp500['ticker'].str.replace('.', '-', regex=False)
    sp500.to_csv(cache_file, index=False)
    print(f'Constituents: fetched {len(sp500)}, cached to {cache_file}')
    return sp500


def fetch_prices(tickers, reference_date, end_date=None, cache_dir='cached_data',
                 batch_size=20, batch_delay=2, use_cached=True):
    """Download daily close prices. Incrementally fetches missing tickers from cache."""
    cache_file = os.path.join(_cache_dir(cache_dir, reference_date), 'daily_prices.csv')

    if use_cached and os.path.exists(cache_file):
        cached_df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        missing = [t for t in tickers if t not in cached_df.columns]
        if not missing:
            print(f'Prices: loaded from cache ({len(cached_df.columns)} tickers)')
            return cached_df
        # Fetch only missing tickers and merge into cache
        print(f'Prices: cache hit, fetching {len(missing)} new tickers...')
        new_series = _fetch_ticker_prices(missing, reference_date, end_date,
                                          batch_size, batch_delay)
        if new_series:
            new_df = pd.DataFrame(new_series)
            cached_df = pd.concat([cached_df, new_df], axis=1)
            cached_df.to_csv(cache_file)
            print(f'\n  Updated cache: {len(cached_df.columns)} tickers total')
        return cached_df

    # Full fetch
    all_series = _fetch_ticker_prices(tickers, reference_date, end_date,
                                      batch_size, batch_delay)
    prices_df = pd.DataFrame(all_series)
    prices_df.to_csv(cache_file)
    print(f'\nPrices: {len(prices_df.columns)} tickers, {len(prices_df)} days -> cached')
    return prices_df


def fetch_market_caps(tickers, reference_date, cache_dir='cached_data', use_cached=True):
    """Fetch current market caps. Incrementally fetches missing tickers from cache."""
    cache_file = os.path.join(_cache_dir(cache_dir, reference_date), 'market_caps.csv')

    cached = None
    if use_cached and os.path.exists(cache_file):
        cached = pd.read_csv(cache_file, index_col=0).squeeze('columns')
        missing = [t for t in tickers if t not in cached.index]
        if not missing:
            print(f'Market caps: loaded from cache ({len(cached)} tickers)')
            return cached
        print(f'Market caps: cache hit, fetching {len(missing)} new...')
        tickers = missing  # only fetch what's missing

    mcaps = {}
    total = len(tickers)
    for i, t in enumerate(tickers):
        try:
            mcap = yf.Ticker(t).fast_info.market_cap
            if mcap and mcap > 0:
                mcaps[t] = float(mcap)
        except Exception:
            pass
        if (i + 1) % 20 == 0 or i == total - 1:
            print(f'\rMarket caps: {i + 1}/{total}', end='  ')
            time.sleep(0.1)

    new_s = pd.Series(mcaps, name='market_cap')
    if cached is not None:
        combined = pd.concat([cached, new_s])
        combined.to_csv(cache_file)
        print(f'\n  Updated cache: {len(combined)} tickers total')
        return combined

    new_s.to_csv(cache_file)
    print(f'\nMarket caps: {len(new_s)}/{total} fetched -> cached')
    return new_s


def fetch_sp500_index(reference_date, end_date=None, cache_dir='cached_data',
                      use_cached=True):
    """Fetch S&P 500 index daily close. Returns Series with DatetimeIndex."""
    cache_file = os.path.join(_cache_dir(cache_dir, reference_date), 'sp500_index.csv')

    if use_cached and os.path.exists(cache_file):
        print('S&P 500 index: loaded from cache')
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if isinstance(df, pd.DataFrame):
            return df.iloc[:, 0]
        return df

    end = end_date or (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
    try:
        data = yf.download('^GSPC', start=reference_date, end=end, progress=False)
        idx = data['Close'].dropna()
        if isinstance(idx, pd.DataFrame):
            idx = idx.iloc[:, 0]
        idx.name = 'close'
        idx.to_csv(cache_file)
        print(f'S&P 500 index: {len(idx)} days -> cached')
        return idx
    except Exception as e:
        print(f'S&P 500 index: FAILED ({e})')
        return None
