"""Stock universe: ~65 liquid US large caps with sector/industry labels.

Sector/industry labels follow a GICS-like scheme and are used by the
IndNeutralize alphas. The paper allows any binary industry classification;
`subindustry` falls back to `industry` here.
"""

# ticker -> (sector, industry)
UNIVERSE = {
    # Information Technology
    "AAPL": ("Technology", "Hardware"),
    "MSFT": ("Technology", "Software"),
    "NVDA": ("Technology", "Semiconductors"),
    "AVGO": ("Technology", "Semiconductors"),
    "ORCL": ("Technology", "Software"),
    "CRM": ("Technology", "Software"),
    "AMD": ("Technology", "Semiconductors"),
    "ADBE": ("Technology", "Software"),
    "CSCO": ("Technology", "Networking"),
    "INTC": ("Technology", "Semiconductors"),
    "QCOM": ("Technology", "Semiconductors"),
    "TXN": ("Technology", "Semiconductors"),
    "IBM": ("Technology", "IT Services"),
    "NOW": ("Technology", "Software"),
    # Communication Services
    "GOOGL": ("Communication", "Internet"),
    "META": ("Communication", "Internet"),
    "NFLX": ("Communication", "Media"),
    "DIS": ("Communication", "Media"),
    "CMCSA": ("Communication", "Telecom"),
    "TMUS": ("Communication", "Telecom"),
    "VZ": ("Communication", "Telecom"),
    "T": ("Communication", "Telecom"),
    # Consumer Discretionary
    "AMZN": ("Consumer Discretionary", "E-Commerce"),
    "TSLA": ("Consumer Discretionary", "Autos"),
    "HD": ("Consumer Discretionary", "Retail"),
    "MCD": ("Consumer Discretionary", "Restaurants"),
    "NKE": ("Consumer Discretionary", "Apparel"),
    "SBUX": ("Consumer Discretionary", "Restaurants"),
    "LOW": ("Consumer Discretionary", "Retail"),
    "BKNG": ("Consumer Discretionary", "Travel"),
    # Financials
    "JPM": ("Financials", "Banks"),
    "BAC": ("Financials", "Banks"),
    "WFC": ("Financials", "Banks"),
    "GS": ("Financials", "Capital Markets"),
    "MS": ("Financials", "Capital Markets"),
    "C": ("Financials", "Banks"),
    "BLK": ("Financials", "Asset Management"),
    "AXP": ("Financials", "Consumer Finance"),
    "V": ("Financials", "Payments"),
    "MA": ("Financials", "Payments"),
    # Health Care
    "UNH": ("Health Care", "Managed Care"),
    "JNJ": ("Health Care", "Pharma"),
    "LLY": ("Health Care", "Pharma"),
    "PFE": ("Health Care", "Pharma"),
    "MRK": ("Health Care", "Pharma"),
    "ABBV": ("Health Care", "Pharma"),
    "TMO": ("Health Care", "Life Sciences"),
    "ABT": ("Health Care", "Medical Devices"),
    # Consumer Staples
    "PG": ("Consumer Staples", "Household Products"),
    "KO": ("Consumer Staples", "Beverages"),
    "PEP": ("Consumer Staples", "Beverages"),
    "COST": ("Consumer Staples", "Retail"),
    "WMT": ("Consumer Staples", "Retail"),
    "PM": ("Consumer Staples", "Tobacco"),
    "MDLZ": ("Consumer Staples", "Food"),
    # Energy
    "XOM": ("Energy", "Integrated Oil"),
    "CVX": ("Energy", "Integrated Oil"),
    "COP": ("Energy", "E&P"),
    "SLB": ("Energy", "Oil Services"),
    # Industrials
    "CAT": ("Industrials", "Machinery"),
    "BA": ("Industrials", "Aerospace"),
    "HON": ("Industrials", "Conglomerates"),
    "UPS": ("Industrials", "Logistics"),
    "GE": ("Industrials", "Conglomerates"),
    "DE": ("Industrials", "Machinery"),
    "RTX": ("Industrials", "Aerospace"),
    "UNP": ("Industrials", "Railroads"),
    # Materials
    "LIN": ("Materials", "Chemicals"),
    "APD": ("Materials", "Chemicals"),
    # Utilities
    "NEE": ("Utilities", "Electric"),
    "DUK": ("Utilities", "Electric"),
    "SO": ("Utilities", "Electric"),
    # Real Estate
    "PLD": ("Real Estate", "Industrial REIT"),
    "AMT": ("Real Estate", "Specialized REIT"),
}

TICKERS = sorted(UNIVERSE)


# ticker -> (sector, industry) for the QQQ / Nasdaq-100 universe.
# Approximate current membership (a static snapshot applied to history, so it
# carries the same survivorship caveat as the core universe). Nasdaq-100
# excludes financials by construction, so it is far more tech-concentrated;
# the IndNeutralize alphas therefore neutralize within a narrower sector set.
QQQ_UNIVERSE = {
    # Information Technology
    "AAPL": ("Technology", "Hardware"),
    "MSFT": ("Technology", "Software"),
    "NVDA": ("Technology", "Semiconductors"),
    "AVGO": ("Technology", "Semiconductors"),
    "AMD": ("Technology", "Semiconductors"),
    "QCOM": ("Technology", "Semiconductors"),
    "INTC": ("Technology", "Semiconductors"),
    "TXN": ("Technology", "Semiconductors"),
    "AMAT": ("Technology", "Semiconductor Equipment"),
    "LRCX": ("Technology", "Semiconductor Equipment"),
    "KLAC": ("Technology", "Semiconductor Equipment"),
    "MU": ("Technology", "Semiconductors"),
    "ADI": ("Technology", "Semiconductors"),
    "NXPI": ("Technology", "Semiconductors"),
    "MRVL": ("Technology", "Semiconductors"),
    "MCHP": ("Technology", "Semiconductors"),
    "ASML": ("Technology", "Semiconductor Equipment"),
    "ON": ("Technology", "Semiconductors"),
    "GFS": ("Technology", "Semiconductors"),
    "ARM": ("Technology", "Semiconductors"),
    "ADBE": ("Technology", "Software"),
    "CRWD": ("Technology", "Software"),
    "PANW": ("Technology", "Software"),
    "FTNT": ("Technology", "Software"),
    "ZS": ("Technology", "Software"),
    "INTU": ("Technology", "Software"),
    "ADSK": ("Technology", "Software"),
    "CDNS": ("Technology", "Software"),
    "SNPS": ("Technology", "Software"),
    "WDAY": ("Technology", "Software"),
    "TEAM": ("Technology", "Software"),
    "DDOG": ("Technology", "Software"),
    "APP": ("Technology", "Software"),
    "MSTR": ("Technology", "Software"),
    "CSCO": ("Technology", "Networking"),
    "CTSH": ("Technology", "IT Services"),
    "CDW": ("Technology", "IT Services"),
    "ADP": ("Technology", "IT Services"),
    "PYPL": ("Technology", "Payments"),
    # Communication Services
    "GOOGL": ("Communication", "Internet"),
    "GOOG": ("Communication", "Internet"),
    "META": ("Communication", "Internet"),
    "NFLX": ("Communication", "Media"),
    "CMCSA": ("Communication", "Telecom"),
    "TMUS": ("Communication", "Telecom"),
    "CHTR": ("Communication", "Telecom"),
    "WBD": ("Communication", "Media"),
    "TTWO": ("Communication", "Media"),
    "TTD": ("Communication", "Media"),
    # Consumer Discretionary
    "AMZN": ("Consumer Discretionary", "E-Commerce"),
    "TSLA": ("Consumer Discretionary", "Autos"),
    "MELI": ("Consumer Discretionary", "E-Commerce"),
    "PDD": ("Consumer Discretionary", "E-Commerce"),
    "BKNG": ("Consumer Discretionary", "Travel"),
    "ABNB": ("Consumer Discretionary", "Travel"),
    "MAR": ("Consumer Discretionary", "Travel"),
    "ORLY": ("Consumer Discretionary", "Retail"),
    "ROST": ("Consumer Discretionary", "Retail"),
    "LULU": ("Consumer Discretionary", "Apparel"),
    "CPRT": ("Consumer Discretionary", "Auto Services"),
    "DASH": ("Consumer Discretionary", "E-Commerce"),
    # Consumer Staples
    "COST": ("Consumer Staples", "Retail"),
    "PEP": ("Consumer Staples", "Beverages"),
    "MDLZ": ("Consumer Staples", "Food"),
    "MNST": ("Consumer Staples", "Beverages"),
    "KDP": ("Consumer Staples", "Beverages"),
    "KHC": ("Consumer Staples", "Food"),
    "CCEP": ("Consumer Staples", "Beverages"),
    # Health Care
    "AMGN": ("Health Care", "Biotech"),
    "GILD": ("Health Care", "Biotech"),
    "VRTX": ("Health Care", "Biotech"),
    "REGN": ("Health Care", "Biotech"),
    "MRNA": ("Health Care", "Biotech"),
    "ISRG": ("Health Care", "Medical Devices"),
    "DXCM": ("Health Care", "Medical Devices"),
    "IDXX": ("Health Care", "Diagnostics"),
    "GEHC": ("Health Care", "Medical Devices"),
    # Industrials
    "HON": ("Industrials", "Conglomerates"),
    "CSX": ("Industrials", "Railroads"),
    "PCAR": ("Industrials", "Machinery"),
    "CTAS": ("Industrials", "Business Services"),
    "FAST": ("Industrials", "Distribution"),
    "ODFL": ("Industrials", "Logistics"),
    "PAYX": ("Industrials", "Business Services"),
    "VRSK": ("Industrials", "Business Services"),
    "AXON": ("Industrials", "Aerospace"),
    # Utilities
    "AEP": ("Utilities", "Electric"),
    "EXC": ("Utilities", "Electric"),
    "XEL": ("Utilities", "Electric"),
    "CEG": ("Utilities", "Electric"),
    # Energy
    "FANG": ("Energy", "E&P"),
    "BKR": ("Energy", "Oil Services"),
    # Materials
    "LIN": ("Materials", "Chemicals"),
}

QQQ_TICKERS = sorted(QQQ_UNIVERSE)

# Registry so callers can select a universe by name.
UNIVERSES = {
    "core": UNIVERSE,
    "qqq": QQQ_UNIVERSE,
}


def get_universe(name: str = "core") -> dict:
    """Return the {ticker: (sector, industry)} mapping for a named universe."""
    try:
        return UNIVERSES[name]
    except KeyError:
        raise ValueError(
            f"unknown universe {name!r}; choose from {sorted(UNIVERSES)}")
