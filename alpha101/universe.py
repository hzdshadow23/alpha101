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
