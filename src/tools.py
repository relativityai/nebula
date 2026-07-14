"""
Voyager API Tools for AI Agent

All tools are async functions that call the Voyager API at localhost:8001.
Tools are organized into categories:
  A. Data Source / Discovery
  B. Stock Data (one per data type)
  C. Financial Analysis
  D. Document & PDF
  E. Market Reference
  F. Web Sources
  G. Mutual Fund
  H. Macro & News
  I. Composite / Multi-step
"""

import os
import json
import inspect
import asyncio
from typing import List, Optional, Union

import httpx
from pydantic import create_model


VOYAGER_BASE = os.getenv("VOYAGER_URL", "http://localhost:8001")
DEFAULT_TIMEOUT = 30
PDF_TIMEOUT = 60


# ──────────────────────────────────────────────────────────────────────
# Utility: build a Pydantic input model from a function signature
# ──────────────────────────────────────────────────────────────────────

def func_to_model(func):
    sig = inspect.signature(func)
    fields = {}
    for name, param in sig.parameters.items():
        annotation = param.annotation if param.annotation != inspect._empty else str
        default = ... if param.default == inspect._empty else param.default
        fields[name] = (annotation, default)
    return create_model(f"{func.__name__}_Input", **fields)


# ──────────────────────────────────────────────────────────────────────
# Tool registry (for sync / CLI usage)
# ──────────────────────────────────────────────────────────────────────

class ToolSpec:
    def __init__(self, func, name: str, description: Optional[str]):
        self.name = name
        self.description = description
        self.handler = func
        self.input_model = func_to_model(func)


class Tools:
    def __init__(self):
        self.tools = {}

    def register(self, tools: Union[ToolSpec, List[ToolSpec]]):
        if isinstance(tools, ToolSpec):
            tools = [tools]
        for tool in tools:
            self.tools[tool.name] = tool

    def list_tools(self):
        return list(self.tools.keys())

    def model(self, name: str):
        return self.tools[name].input_model

    def execute(self, name: str, **kwargs):
        tool = self.tools[name]
        validated = tool.input_model(**kwargs)
        return tool.handler(**validated.model_dump())


# ──────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────

async def _get(endpoint: str, params: dict = None, timeout: int = DEFAULT_TIMEOUT, max_chars: int = 500000) -> str:
    """Generic async GET helper that returns JSON as a string."""
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(
                f"{VOYAGER_BASE}{endpoint}",
                params=params or {},
                timeout=timeout,
            )
            if resp.status_code != 200:
                return f"Error: {endpoint} returned status {resp.status_code}: {resp.text[:500]}"
            return resp.text[:max_chars]
        except Exception as e:
            return f"Error calling {endpoint}: {str(e)}"


async def _post(endpoint: str, params: dict = None, timeout: int = DEFAULT_TIMEOUT) -> str:
    """Generic async POST helper that returns JSON as a string."""
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(
                f"{VOYAGER_BASE}{endpoint}",
                params=params or {},
                timeout=timeout,
            )
            if resp.status_code != 200:
                return f"Error: {endpoint} returned status {resp.status_code}: {resp.text[:500]}"
            return resp.text[:50000]
        except Exception as e:
            return f"Error calling {endpoint}: {str(e)}"


# =====================================================================
# A. Data Source / Discovery Tools
# =====================================================================

async def check_api_health() -> str:
    """Check if the Voyager API server is alive and responsive. Use this to verify connectivity before making other API calls."""
    return await _get("/")


async def list_data_sources() -> str:
    """List all available equity data sources (e.g. NSE for India, SEC for USA). Returns source IDs and exchange names. Use this to determine which source to use for a given market."""
    return await _get("/equity/sources")


async def list_supported_countries() -> str:
    """List all supported countries with their codes (e.g. in=India, us=USA). Use this to determine valid country codes for other tool parameters."""
    return await _get("/equity/countries")


async def pull_stock_data(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Pull raw stock data from the exchange into the MongoDB database. This fetches announcements, quarterly results, annual reports, shareholding patterns, and corporate info. MUST be called first for any new symbol before status, metrics, or ratio tools will have data available. Note: this may take 30-60 seconds for the first call on a symbol."""
    return await _post(
        "/equity/data/pull",
        params={"symbol": symbol, "country": country, "source": source},
        timeout=120,
    )


# =====================================================================
# B. Stock Data Tools — one per data type
# =====================================================================

async def fetch_corporate_info(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch corporate information for a stock including ISIN, industry classification, listing details, and company name. Use this to get basic company metadata."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "corp-info", "country": country, "source": source},
    )


async def fetch_shareholding_pattern(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch raw shareholding pattern data showing the historical breakdown of who owns the company: promoters (owners/managers), FII (foreign institutional investors), DII (domestic institutional investors), and public/retail. Each record contains date, percentage holdings by category. Use this for ownership analysis and detecting insider buying/selling trends."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "shareholding-pattern", "country": country, "source": source},
    )


async def fetch_equity_announcements(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch all corporate announcements for a stock from the exchange. Announcements include: earnings transcripts, investor presentations, dividend declarations, board meeting results, buyback offers, mergers, regulatory filings, and more. Each announcement has a date, description category, and attachment URLs (PDFs). Use this to find specific documents like transcripts or presentations — filter by the 'desc' or 'attchmntText' fields for the document type you need."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "announcements-equity", "country": country, "source": source},
        max_chars=2000000,
    )


async def fetch_sme_announcements(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch SME (Small and Medium Enterprise) specific corporate announcements. Use this only for SME-listed stocks, not for mainboard equities."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "announcements-sme", "country": country, "source": source},
    )


async def fetch_annual_reports(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch list of available annual reports for a stock with PDF download URLs, file sizes, and filing dates. Returns the annual reports sorted by year. Use the PDF URL from the most recent report with read_pdf_document to extract the full text content."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "annual-reports", "country": country, "source": source},
    )


async def fetch_event_calendar(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch upcoming and recent corporate events for a stock including board meeting dates, result announcement dates, AGMs, book closures, and dividend record dates. Use this to find when the next results are being announced or upcoming corporate actions."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "event-calendar", "country": country, "source": source},
    )


async def fetch_quarterly_results(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch quarterly financial results filing history for a stock. Contains filing dates, XBRL data links, whether results are consolidated/standalone, audited/unaudited, and the reporting period. Use this to see when quarterly results were filed and access the raw XBRL data."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "quarterly-results", "country": country, "source": source},
    )


async def fetch_annual_results(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch annual financial results filing history for a stock. Contains annual filing dates, XBRL data links, and reporting periods. Use this for year-end financial analysis."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "annual-results", "country": country, "source": source},
    )


async def fetch_integrated_filings(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch integrated XBRL filings that combine financial results and shareholding data in a single structured document. These are the most comprehensive filings available, containing both the P&L/balance sheet data and shareholding patterns together."""
    return await _get(
        "/equity/data",
        params={"symbol": symbol, "types": "integrated-filing", "country": country, "source": source},
    )


# =====================================================================
# C. Financial Analysis Tools
# =====================================================================

async def get_stock_data_status(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Get the data pull status and availability for a stock. Shows when data was last pulled, how many records exist per collection (announcements, quarterly-results, shareholding-pattern, annual-reports, etc.), and financial breakdowns. Use this to check if data is available before calling other tools, and to see what data collections have been populated."""
    return await _get(
        "/equity/data/status",
        params={"symbol": symbol, "country": country, "source": source},
    )


async def get_financial_metrics(
    symbol: str,
    country: str = "in",
    source: str = "nse",
    collections: List[str] = None,
    metrics: List[str] = None,
    limit: int = 0,
) -> str:
    """Retrieve raw and parsed financial metrics from the database for a stock. Returns time-series data from XBRL filings including revenue, profit, assets, liabilities, EPS, and more.

    Optional parameters:
    - collections: Filter by specific data collections (e.g. ['quarterly-financials', 'shareholding-financials']). Use list_available_metrics to see valid collection names.
    - metrics: Filter by specific metric tags (e.g. ['RevenueFromOperations', 'ProfitLossForPeriod']). Use list_available_metrics to see valid metric IDs.
    - limit: Maximum number of records to return (0 = all).

    Use this for detailed financial data retrieval when you need specific metric time-series."""
    params = {"symbol": symbol, "country": country, "source": source}
    if collections:
        params["collections"] = collections
    if metrics:
        params["metrics"] = metrics
    if limit:
        params["limit"] = limit
    return await _get("/equity/data/metrics", params=params)


async def list_available_metrics(country: str = "in", source: str = "nse") -> str:
    """List the full catalog of all available financial metrics, valuation ratios, and technical indicators organized by category. Categories include: Income Statement, Balance Sheet, Cash Flow, Per Share Data, Profitability Ratios, Return Ratios, Capital Structure, Liquidity, Cash Flow Ratios, Earnings Quality, Growth Metrics, Valuation Ratios, and Technical Indicators. Use this to discover what metrics are available before calling get_financial_metrics or compute_financial_ratios."""
    return await _get(
        "/equity/data/metrics/available",
        params={"country": country, "source": source},
    )


async def list_available_ratios(country: str = "in", source: str = "nse") -> str:
    """List all available financial ratio categories and their definitions. Categories: profitability (NPM, OPM, pre-tax margin, interest cost ratio), return (ROA, ROE, ROCE), capital_structure (debt-to-equity, equity ratio, financial leverage), liquidity (cash ratio, operating cash flow ratio), cash_flow (OCF margin, OCF to net income), earnings_quality (dilution impact), and growth (revenue/profit/EPS QoQ and YoY growth). Use this to understand what ratios can be computed."""
    return await _get(
        "/equity/data/ratios/available",
        params={"country": country, "source": source},
    )


async def compute_financial_ratios(
    symbol: str,
    country: str = "in",
    source: str = "nse",
    consolidated: str = "Consolidated",
) -> str:
    """Compute comprehensive financial ratios, growth metrics, valuation multiples, and technical indicators for a stock. Returns: current_price, valuation dict (P/E, P/B, P/S, P/CF, PEG ratios), and historical records with profitability ratios (NPM, OPM), return ratios (ROA, ROE, ROCE), capital structure (D/E, leverage), growth (revenue/profit/EPS QoQ and YoY), and earnings quality metrics. Use consolidated='Standalone' for standalone financials. This is the most comprehensive single-tool financial analysis call."""
    return await _get(
        "/equity/data/ratios",
        params={
            "symbol": symbol,
            "country": country,
            "source": source,
            "consolidated": consolidated,
        },
    )


# =====================================================================
# D. Document & PDF Tools
# =====================================================================

async def read_pdf_document(url: str, symbol: str = "", country: str = "in") -> str:
    """Fetch a PDF document from NSE archives and extract its full text content. Use this with URLs from fetch_equity_announcements (attchmntFile field) or fetch_annual_reports (fileName field) to read transcripts, presentations, annual reports, board meeting outcomes, and other corporate filings. Returns the complete text of the PDF."""
    return await _get(
        "/equity/read-pdf",
        params={"url": url, "symbol": symbol, "country": country},
        timeout=PDF_TIMEOUT,
    )


# =====================================================================
# E. Market Reference Tools
# =====================================================================

async def list_industries(country: str = "in", source: str = "nse") -> str:
    """List available industry classifications for the specified country. Use this to understand the industry taxonomy used for stock classification."""
    return await _get(
        "/equity/industries",
        params={"country": country, "source": source},
    )


async def list_sectors(country: str = "in", source: str = "nse") -> str:
    """List available sector classifications for the specified country. Use this to understand the sector taxonomy used for stock classification."""
    return await _get(
        "/equity/sectors",
        params={"country": country, "source": source},
    )


async def list_market_indices(country: str = "in", source: str = "nse") -> str:
    """List available market indices for the specified country (e.g. NIFTY 50, SENSEX, sectoral indices). Use this to find which indices a stock belongs to or to get index composition data."""
    return await _get(
        "/equity/indices",
        params={"country": country, "source": source},
    )


async def list_web_sources(country: str = "in", source: str = None) -> str:
    """List available web screening sources for stock analysis. Currently available: Screener.in (financial ratios, peer comparison, charts) and Trendlyne (momentum scores, durability scores, valuation metrics). Returns source IDs and types. Use the ID with fetch_web_source_data to fetch live data."""
    params = {"country": country}
    if source:
        params["source"] = source
    return await _get("/equity/web/sources", params=params)


# =====================================================================
# F. Web Source Tools
# =====================================================================

async def fetch_web_source_data(id: str, symbol: str, country: str = "in", source: str = "nse") -> str:
    """Fetch live content from a stock analysis web source (Screener.in or Trendlyne). Returns HTML content containing financial data, peer comparisons, charts, transcripts, and presentations. The HTML is text-stripped for readability. Use list_web_sources to get valid source IDs. Useful for getting Screener-style financial summaries or Trendlyne momentum/durability scores."""
    return await _get(
        "/equity/web/data",
        params={"id": id, "symbol": symbol, "country": country, "source": source},
        timeout=45,
    )


# =====================================================================
# G. Mutual Fund Tools
# =====================================================================

async def list_mutual_fund_categories() -> str:
    """List available mutual fund categories and sub-categories in India (equity, debt, hybrid, index funds, ELSS, etc.). Use this to discover valid category filters before calling get_mutual_fund_data."""
    return await _get("/fund/in/available")


async def get_mutual_fund_data(scheme: str) -> str:
    """Fetch detailed data for a specific mutual fund scheme by name or code. Returns NAV, holdings breakdown, performance history, expense ratio, AUM, and fund manager details. Pass the scheme name or code as the identifier."""
    return await _get(
        "/fund/in/data",
        params={"scheme": scheme},
    )


# =====================================================================
# H. Macro & News Tools
# =====================================================================

async def list_macro_indicators(country: str = "in") -> str:
    """List available macroeconomic indicators for the specified country. Indicators may include GDP, inflation rate, interest rates, IIP, fiscal deficit, etc. Use this to discover what macro data is available before calling get_macro_data."""
    return await _get(
        "/macro/available",
        params={"country": country},
    )


async def get_macro_data(indicator: str, country: str = "in") -> str:
    """Fetch time-series macroeconomic data for a specific indicator and country. Examples: indicator='gdp' for GDP data, indicator='inflation' for inflation rate. Use list_macro_indicators first to see valid indicator names."""
    return await _get(
        "/macro/data",
        params={"indicator": indicator, "country": country},
    )


async def list_news_sources(country: str = "in") -> str:
    """List available news sources and categories for the specified country. Categories may include business news, market news, economy news, sector-specific news, etc. Use this to understand what news sources are available."""
    return await _get(
        "/news/available",
        params={"country": country},
    )


async def search_news(query: str, country: str = "in") -> str:
    """Fetch recent news articles matching the query. The query can be a stock symbol (e.g. 'TCS'), company name (e.g. 'Tata Consultancy'), or topic (e.g. 'interest rate hike'). Returns article titles, URLs, snippets, and publication dates. Use this for sentiment analysis, event tracking, or staying updated on company/sector news."""
    return await _get(
        "/news/data",
        params={"query": query, "country": country},
    )


# =====================================================================
# I. Composite / Multi-step Tools
# =====================================================================

async def _fetch_announcements_raw(symbol: str, country: str = "in", source: str = "nse") -> list:
    """Internal helper: fetch all announcements via streaming to avoid JSON truncation."""
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(
                f"{VOYAGER_BASE}/equity/data",
                params={"symbol": symbol, "types": "announcements-equity", "country": country, "source": source},
                timeout=60,
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            return data.get("data", {}).get("announcements-equity", [])
        except Exception:
            return []


async def read_latest_transcript(symbol: str, country: str = "in") -> str:
    """Get the full text of the latest earnings call transcript for a company.

    Workflow:
    1. Fetches all equity announcements for the stock
    2. Filters for announcements with PDF attachments that mention 'transcript' in the description or attachment text
    3. Takes the most recent transcript PDF URL
    4. Extracts the full text content from the PDF

    Use this when you need to analyze what management said in the most recent earnings call. Returns the complete transcript text."""
    all_items = await _fetch_announcements_raw(symbol, country=country)
    if not all_items:
        return f"No announcements data found for {symbol}. Try calling pull_stock_data first."

    transcript_items = [
        item for item in all_items
        if item.get("attchmntFile")
        and item["attchmntFile"] != "-"
        and "transcript" in (
            (item.get("desc") or "")
            + " "
            + (item.get("attchmntText") or "")
        ).lower()
    ]

    if not transcript_items:
        return f"No transcript announcements found for {symbol}. Try fetching announcements directly with fetch_equity_announcements."

    latest = transcript_items[0]
    url = latest["attchmntFile"]
    date = latest.get("an_dt", "unknown date")

    result = await read_pdf_document(url, symbol=symbol, country=country)
    return f"Transcript from {date}:\n\n{result}"


async def read_latest_presentation(symbol: str, country: str = "in") -> str:
    """Get the full text of the latest investor presentation for a company.

    Workflow:
    1. Fetches all equity announcements for the stock
    2. Filters for announcements with PDF attachments that mention 'presentation' or 'investor presentation' in the description or attachment text
    3. Takes the most recent presentation PDF URL
    4. Extracts the full text content from the PDF

    Use this when you need to understand what the company presented to investors (strategy, outlook, segment performance). Returns the complete presentation text."""
    all_items = await _fetch_announcements_raw(symbol, country=country)
    if not all_items:
        return f"No announcements data found for {symbol}. Try calling pull_stock_data first."

    presentation_items = [
        item for item in all_items
        if item.get("attchmntFile")
        and item["attchmntFile"] != "-"
        and any(kw in (
            (item.get("desc") or "")
            + " "
            + (item.get("attchmntText") or "")
        ).lower() for kw in ["presentation", "investor presentation", "investor day"])
    ]

    if not presentation_items:
        return f"No presentation announcements found for {symbol}. Try fetching announcements directly with fetch_equity_announcements."

    latest = presentation_items[0]
    url = latest["attchmntFile"]
    date = latest.get("an_dt", "unknown date")

    result = await read_pdf_document(url, symbol=symbol, country=country)
    return f"Presentation from {date}:\n\n{result}"


async def search_company_documents(symbol: str, keyword: str, country: str = "in") -> str:
    """Search through all corporate announcements for a stock to find documents matching a keyword.

    Searches both the announcement description ('desc' field) and attachment text ('attchmntText' field).

    Examples:
    - keyword='dividend' → find all dividend-related announcements
    - keyword='buyback' → find buyback offers
    - keyword='merger' or 'amalgamation' → find M&A activity
    - keyword='result' → find result announcements

    Returns a summary of matching announcements with dates, descriptions, and attachment URLs."""
    all_items = await _fetch_announcements_raw(symbol, country=country)
    if not all_items:
        return f"No announcements data found for {symbol}. Try calling pull_stock_data first."

    keyword_lower = keyword.lower()

    matches = [
        item for item in all_items
        if keyword_lower in (
            (item.get("desc") or "")
            + " "
            + (item.get("attchmntText") or "")
        ).lower()
    ]

    if not matches:
        return f"No announcements found for '{keyword}' in {symbol}"

    results = []
    for item in matches[:20]:
        results.append({
            "date": item.get("an_dt"),
            "description": item.get("desc"),
            "text_preview": (item.get("attchmntText") or "")[:200],
            "attachment_url": item.get("attchmntFile"),
            "has_pdf": item.get("attchmntFile") not in (None, "-"),
        })

    return json.dumps({
        "query": keyword,
        "symbol": symbol,
        "total_matches": len(matches),
        "showing": len(results),
        "results": results,
    }, indent=2)


async def read_annual_report(symbol: str, country: str = "in") -> str:
    """Read the full text content of the latest annual report for a company.

    Workflow:
    1. Fetches the list of available annual reports
    2. Takes the most recent report PDF URL
    3. Extracts the full text content from the PDF

    Use this when you need to analyze the annual report for governance info, MD&A, financial statements, or business overview. Note: annual reports are typically 100-300 pages, so the text may be very long."""
    raw = await fetch_annual_reports(symbol, country=country)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return f"Error: Could not parse annual reports response for {symbol}"

    ar_data = data.get("data", {})
    if isinstance(ar_data, dict):
        reports = ar_data.get("data", [])
    elif isinstance(ar_data, list):
        reports = ar_data
    else:
        return f"No annual report data found for {symbol}"

    if not reports:
        return f"No annual reports found for {symbol}"

    latest = reports[0]
    url = latest.get("fileName", "")
    year = f"{latest.get('fromYr', '?')}-{latest.get('toYr', '?')}"

    if not url:
        return f"No PDF URL found in the latest annual report for {symbol}"

    result = await read_pdf_document(url, symbol=symbol, country=country)
    return f"Annual Report {year}:\n\n{result}"


async def get_stock_overview(symbol: str, country: str = "in", source: str = "nse") -> str:
    """Get a comprehensive stock overview combining data from multiple tools in a single call.

    Returns:
    1. Data pull status (what data is available and when it was last updated)
    2. Current financial ratios (P/E, P/B, PEG, profitability, returns, growth)
    3. Key financial metrics (latest revenue, profit, EPS, shareholding)

    Use this as a one-stop overview when starting research on a stock. For deeper analysis, use the individual tools."""
    results = {}

    # 1. Data status
    status_raw = await get_stock_data_status(symbol, country=country, source=source)
    try:
        results["data_status"] = json.loads(status_raw)
    except json.JSONDecodeError:
        results["data_status"] = status_raw

    # 2. Financial ratios
    ratios_raw = await compute_financial_ratios(symbol, country=country, source=source)
    try:
        results["financial_ratios"] = json.loads(ratios_raw)
    except json.JSONDecodeError:
        results["financial_ratios"] = ratios_raw

    # 3. Key metrics (latest 2 records)
    metrics_raw = await get_financial_metrics(symbol, country=country, source=source, limit=2)
    try:
        results["financial_metrics"] = json.loads(metrics_raw)
    except json.JSONDecodeError:
        results["financial_metrics"] = metrics_raw

    return json.dumps(results, indent=2, default=str)[:50000]


# ──────────────────────────────────────────────────────────────────────
# Registry — all tools
# ──────────────────────────────────────────────────────────────────────

ALL_TOOL_FUNCS = [
    # A. Discovery
    check_api_health,
    list_data_sources,
    list_supported_countries,
    pull_stock_data,
    # B. Stock Data
    fetch_corporate_info,
    fetch_shareholding_pattern,
    fetch_equity_announcements,
    fetch_sme_announcements,
    fetch_annual_reports,
    fetch_event_calendar,
    fetch_quarterly_results,
    fetch_annual_results,
    fetch_integrated_filings,
    # C. Financial Analysis
    get_stock_data_status,
    get_financial_metrics,
    list_available_metrics,
    list_available_ratios,
    compute_financial_ratios,
    # D. PDF
    read_pdf_document,
    # E. Market Reference
    list_industries,
    list_sectors,
    list_market_indices,
    list_web_sources,
    # F. Web Sources
    fetch_web_source_data,
    # G. Mutual Fund
    list_mutual_fund_categories,
    get_mutual_fund_data,
    # H. Macro & News
    list_macro_indicators,
    get_macro_data,
    list_news_sources,
    search_news,
    # I. Composite
    read_latest_transcript,
    read_latest_presentation,
    search_company_documents,
    read_annual_report,
    get_stock_overview,
]

# Build sync tool specs for CLI usage
tool_specs = [
    ToolSpec(func=func, name=func.__name__, description=func.__doc__)
    for func in ALL_TOOL_FUNCS
]

toolmanager = Tools()
toolmanager.register(tools=tool_specs)


# ──────────────────────────────────────────────────────────────────────
# Entry point for quick testing
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Registered {len(toolmanager.list_tools())} tools:")
    for name in toolmanager.list_tools():
        print(f"  - {name}")
