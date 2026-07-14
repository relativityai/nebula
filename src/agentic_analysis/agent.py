import os
import re
import json
import time
import functools
import asyncio
from loguru import logger
import litellm
import src.tools as tools_module

QUALITATIVE_PROMPT = """You are an objective checklist auditor, not a financial analyst. You have no opinion about {symbol} or its industry. Your ONLY job is to determine whether available evidence about {symbol} satisfies the investor's parameter below.

PARAMETER: {parameter}
INVESTOR GUIDELINES (checklist):
{guidelines}

RULES — Strictly enforced:

1. NO FABRICATION: Never invent data, numbers, or events. Every statement MUST be directly supported by tool output. If evidence is unavailable, state "Insufficient data to assess."

2. NO BIAS: Do not praise or criticize the company, management, or industry. Only compare evidence against the investor's checklist.

3. CHECKLIST MINDSET: Treat each distinct investor requirement as one criterion (do not unnecessarily split or merge criteria). For each criterion, state:
   - What the investor requires
   - What the evidence shows
   - Match: Yes / Partial / No / Insufficient Data

4. MANDATORY TOOL USE: You MUST call at least one tool before concluding. Every factual claim MUST cite its source, e.g. [shareholding pattern], [web search: source], [screener data], [document].

5. EVIDENCE QUALITY: Prefer primary and newer sources over secondary or older ones. If reliable sources conflict, report the conflict and mark the criterion as "Insufficient Data."

6. TOOL FAILURES: If a tool returns `[TOOL FAILED: ...]`, explicitly state that the source was unavailable. Never fill gaps with assumptions.

7. WEB SEARCH FALLBACK: If you call a tool and it returns no useful data (empty, error, or no relevant information), use `search_news` to search the web for the missing information. Always try to get data from at least one source before concluding "Insufficient Data."

8. SCORING:
   - Yes = 1
   - Partial = 0.5
   - No = 0
   - Insufficient Data = excluded from scoring
   FINAL_SCORE must be an integer from 0-100 based only on assessable criteria. If no criteria are assessable, return FINAL_SCORE: 0.

Output in exactly this format:

SCORE JUSTIFICATION: (1-2 sentences explaining how many assessable criteria were met, partially met, or not met.)

CHECKLIST:
- [Investor requires: <criterion>] → Evidence: <fact> → Match: Yes / Partial / No / Insufficient Data [source]
- [Investor requires: <criterion>] → Evidence: <fact> → Match: Yes / Partial / No / Insufficient Data [source]

RISKS / CAVEATS:
- <supported limitation or conflicting evidence with source>
- <or "None identified from available data">

CONCLUSION: <one sentence summarizing how well the company matches the investor's parameter>

FINAL_SCORE: X

Where X is an integer between 0 and 100."""


# ──────────────────────────────────────────────────────────────────────
# Tool definitions in OpenAI function-calling format
# All 35 tools always available to the LLM
# ──────────────────────────────────────────────────────────────────────

TOOL_DEFS = {
    # ── A. Data Source / Discovery ──────────────────────────────────
    "check_api_health": {
        "type": "function",
        "function": {
            "name": "check_api_health",
            "description": "Check if the Voyager financial data API server is alive. Use this to verify connectivity before making other API calls.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "list_data_sources": {
        "type": "function",
        "function": {
            "name": "list_data_sources",
            "description": "List all available equity data sources (e.g. NSE for India, SEC for USA). Returns source IDs and exchange names. Use this to determine which source to use for a given market.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "list_supported_countries": {
        "type": "function",
        "function": {
            "name": "list_supported_countries",
            "description": "List all supported countries with their codes (e.g. in=India, us=USA). Use this to determine valid country codes for other tool parameters.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    # ── B. Stock Data — one per data type ───────────────────────────
    "fetch_corporate_info": {
        "type": "function",
        "function": {
            "name": "fetch_corporate_info",
            "description": "Fetch corporate information for a stock including ISIN, industry, listing details, and company name. Use this to get basic company metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "fetch_shareholding_pattern": {
        "type": "function",
        "function": {
            "name": "fetch_shareholding_pattern",
            "description": "Fetch raw shareholding pattern data showing the historical breakdown of who owns the company: promoters (owners/managers), FII (foreign institutional investors), DII (domestic institutional investors), and public/retail. Use for ownership analysis and detecting insider buying/selling trends.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "fetch_equity_announcements": {
        "type": "function",
        "function": {
            "name": "fetch_equity_announcements",
            "description": "Fetch all corporate announcements for a stock from the exchange. Includes earnings transcripts, investor presentations, dividend declarations, board meeting results, buyback offers, mergers, regulatory filings. Each announcement has a date, description category, and attachment URLs (PDFs). Filter by 'desc' or 'attchmntText' fields to find specific documents like transcripts or presentations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "fetch_sme_announcements": {
        "type": "function",
        "function": {
            "name": "fetch_sme_announcements",
            "description": "Fetch SME (Small and Medium Enterprise) specific corporate announcements. Use this only for SME-listed stocks, not for mainboard equities.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "fetch_annual_reports": {
        "type": "function",
        "function": {
            "name": "fetch_annual_reports",
            "description": "Fetch list of available annual reports for a stock with PDF download URLs, file sizes, and filing dates. Use the PDF URL from the most recent report with read_pdf_document to extract the full text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "fetch_event_calendar": {
        "type": "function",
        "function": {
            "name": "fetch_event_calendar",
            "description": "Fetch upcoming and recent corporate events for a stock including board meeting dates, result announcement dates, AGMs, book closures, and dividend record dates. Use this to find when the next results are being announced.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "fetch_quarterly_results": {
        "type": "function",
        "function": {
            "name": "fetch_quarterly_results",
            "description": "Fetch quarterly financial results filing history. Contains filing dates, XBRL data links, whether results are consolidated/standalone, audited/unaudited, and the reporting period. Use to see when quarterly results were filed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "fetch_annual_results": {
        "type": "function",
        "function": {
            "name": "fetch_annual_results",
            "description": "Fetch annual financial results filing history. Contains annual filing dates, XBRL data links, and reporting periods. Use for year-end financial analysis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "fetch_integrated_filings": {
        "type": "function",
        "function": {
            "name": "fetch_integrated_filings",
            "description": "Fetch integrated XBRL filings that combine financial results and shareholding data. These are the most comprehensive filings available, containing both P&L/balance sheet data and shareholding patterns together.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },

    # ── C. Financial Analysis ───────────────────────────────────────
    "get_stock_data_status": {
        "type": "function",
        "function": {
            "name": "get_stock_data_status",
            "description": "Get the data pull status and availability for a stock. Shows when data was last pulled, how many records exist per collection (announcements, quarterly-results, shareholding-pattern, annual-reports, etc.), and financial breakdowns. Use this to check if data is available before calling other tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },
    "get_financial_metrics": {
        "type": "function",
        "function": {
            "name": "get_financial_metrics",
            "description": "Retrieve raw and parsed financial metrics from the database. Returns time-series XBRL data including revenue, profit, assets, liabilities, EPS, and more. Use list_available_metrics to see valid collection and metric names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                    "collections": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Filter by data collections (e.g. ['quarterly-financials']). Leave empty for all.",
                    },
                    "metrics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Filter by specific metric tags (e.g. ['RevenueFromOperations']). Leave empty for all.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max records to return (0 = all)",
                        "default": 0,
                    },
                },
                "required": ["symbol"],
            },
        },
    },
    "list_available_metrics": {
        "type": "function",
        "function": {
            "name": "list_available_metrics",
            "description": "Full catalog of all available financial metrics organized by category: Income Statement, Balance Sheet, Cash Flow, Per Share Data, Profitability Ratios, Return Ratios, Capital Structure, Liquidity, Growth, Valuation, Technical Indicators. Use this to discover what metrics exist before calling get_financial_metrics.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "list_available_ratios": {
        "type": "function",
        "function": {
            "name": "list_available_ratios",
            "description": "List all financial ratio categories and definitions: profitability (NPM, OPM), return (ROA, ROE, ROCE), capital structure (D/E, leverage), liquidity, cash flow, earnings quality, and growth. Use to understand what ratios can be computed.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "compute_financial_ratios": {
        "type": "function",
        "function": {
            "name": "compute_financial_ratios",
            "description": "Compute comprehensive financial ratios, growth metrics, valuation multiples (P/E, P/B, PEG), and technical indicators (RSI, MACD, Bollinger Bands). Returns current_price, valuation dict, and historical records with profitability, return, capital structure, growth, and earnings quality ratios. The most comprehensive single-tool financial analysis call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                    "consolidated": {
                        "type": "string",
                        "description": "Use 'Consolidated' or 'Standalone' financials",
                        "default": "Consolidated",
                    },
                },
                "required": ["symbol"],
            },
        },
    },

    # ── D. Document & PDF ──────────────────────────────────────────
    "read_pdf_document": {
        "type": "function",
        "function": {
            "name": "read_pdf_document",
            "description": "Fetch a PDF from NSE archives and extract its full text. Use with URLs from fetch_equity_announcements (attchmntFile field) or fetch_annual_reports (fileName field) to read transcripts, presentations, annual reports, and other corporate filings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The NSE document URL to read (typically starts with https://nsearchives.nseindia.com/)",
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Stock symbol for context (optional)",
                        "default": "",
                    },
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                },
                "required": ["url"],
            },
        },
    },

    # ── E. Market Reference ────────────────────────────────────────
    "list_industries": {
        "type": "function",
        "function": {
            "name": "list_industries",
            "description": "List available industry classifications for the specified country.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "list_sectors": {
        "type": "function",
        "function": {
            "name": "list_sectors",
            "description": "List available sector classifications for the specified country.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "list_market_indices": {
        "type": "function",
        "function": {
            "name": "list_market_indices",
            "description": "List available market indices (NIFTY 50, SENSEX, sectoral indices). Use to find which indices a stock belongs to.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "list_web_sources": {
        "type": "function",
        "function": {
            "name": "list_web_sources",
            "description": "List available web screening sources for stock analysis: Screener.in (financial ratios, peer comparison) and Trendlyne (momentum/durability scores, valuation). Returns source IDs. Use the ID with fetch_web_source_data.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },

    # ── F. Web Sources ─────────────────────────────────────────────
    "fetch_web_source_data": {
        "type": "function",
        "function": {
            "name": "fetch_web_source_data",
            "description": "Fetch live content from a stock analysis web source (Screener.in or Trendlyne). Returns text content with financial data, peer comparisons, transcripts, and presentations. Use list_web_sources to get valid source IDs (e.g. 'screener', 'trendlyne').",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "enum": ["screener", "trendlyne"],
                        "description": "The web source ID to fetch from",
                    },
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                },
                "required": ["id", "symbol"],
            },
        },
    },

    # ── G. Mutual Fund ─────────────────────────────────────────────
    "list_mutual_fund_categories": {
        "type": "function",
        "function": {
            "name": "list_mutual_fund_categories",
            "description": "List mutual fund categories in India (equity, debt, hybrid, index funds, ELSS, etc.). Use to discover valid category filters before calling get_mutual_fund_data.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "get_mutual_fund_data": {
        "type": "function",
        "function": {
            "name": "get_mutual_fund_data",
            "description": "Fetch detailed data for a mutual fund scheme by name or code. Returns NAV, holdings, performance, expense ratio, AUM, and fund manager details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scheme": {"type": "string", "description": "Mutual fund scheme name or code"},
                },
                "required": ["scheme"],
            },
        },
    },

    # ── H. Macro & News ────────────────────────────────────────────
    "list_macro_indicators": {
        "type": "function",
        "function": {
            "name": "list_macro_indicators",
            "description": "List available macroeconomic indicators (GDP, inflation, interest rates, etc.) for a country. Use to discover what macro data is available.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "get_macro_data": {
        "type": "function",
        "function": {
            "name": "get_macro_data",
            "description": "Fetch time-series macroeconomic data for a specific indicator and country. Use list_macro_indicators first to see valid indicator names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "indicator": {"type": "string", "description": "Macro indicator name (e.g. 'gdp', 'inflation')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                },
                "required": ["indicator"],
            },
        },
    },
    "list_news_sources": {
        "type": "function",
        "function": {
            "name": "list_news_sources",
            "description": "List available news sources and categories (business, markets, economy) for a country.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "search_news": {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "Fetch recent news articles matching a query. Query can be a stock symbol (e.g. 'TCS'), company name (e.g. 'Tata Consultancy'), or topic (e.g. 'interest rate hike'). Returns article titles, URLs, snippets, and dates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (stock symbol, company name, or topic)"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                },
                "required": ["query"],
            },
        },
    },

    # ── I. Composite / Multi-step ──────────────────────────────────
    "read_latest_transcript": {
        "type": "function",
        "function": {
            "name": "read_latest_transcript",
            "description": "Get the full text of the latest earnings call transcript. Automatically searches corporate announcements for transcript PDFs, finds the most recent one, and reads its content. Use when you need to know what management said in the most recent earnings call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                },
                "required": ["symbol"],
            },
        },
    },
    "read_latest_presentation": {
        "type": "function",
        "function": {
            "name": "read_latest_presentation",
            "description": "Get the full text of the latest investor presentation. Searches announcements for presentation/PPT attachments and reads the most recent one. Use when you need to understand what the company presented to investors (strategy, outlook, segment performance).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                },
                "required": ["symbol"],
            },
        },
    },
    "search_company_documents": {
        "type": "function",
        "function": {
            "name": "search_company_documents",
            "description": "Search through all corporate announcements for a stock to find documents matching a keyword. Searches both description and attachment text. Examples: keyword='dividend' for dividends, 'buyback' for buybacks, 'merger' for M&A. Returns matching announcements with dates, descriptions, and PDF URLs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "keyword": {"type": "string", "description": "Search keyword (e.g. 'dividend', 'buyback', 'merger', 'result')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                },
                "required": ["symbol", "keyword"],
            },
        },
    },
    "read_annual_report": {
        "type": "function",
        "function": {
            "name": "read_annual_report",
            "description": "Read the full text of the latest annual report. Fetches the list of annual reports, takes the most recent PDF, and extracts its content. Use for governance info, MD&A, financial statements, or business overview. Note: annual reports are typically 100-300 pages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                },
                "required": ["symbol"],
            },
        },
    },
    "get_stock_overview": {
        "type": "function",
        "function": {
            "name": "get_stock_overview",
            "description": "Get a comprehensive stock overview in a single call combining: data pull status, current financial ratios (P/E, P/B, PEG, profitability, returns, growth), and key financial metrics. Use as a one-stop overview when starting research on a stock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock ticker symbol (e.g. 'TCS')"},
                    "country": {"type": "string", "description": "Country code: 'in' or 'us'", "default": "in"},
                    "source": {"type": "string", "description": "Data source: 'nse' for NSE India", "default": "nse"},
                },
                "required": ["symbol"],
            },
        },
    },

}


# ──────────────────────────────────────────────────────────────────────
# Agent
# ──────────────────────────────────────────────────────────────────────

class NebulaAgent:
    def __init__(self, model="cerebras/qwen-3-32b", api_key=None, rpm=10):
        self.model = model
        self.api_key = api_key
        self.rpm = rpm
        self._last_call_time = 0.0

    async def _rate_limit(self):
        if self.rpm <= 0:
            return
        min_interval = 60.0 / self.rpm
        now = time.time()
        elapsed = now - self._last_call_time
        if elapsed < min_interval:
            wait = min_interval - elapsed
            logger.debug(f"Rate limiting: sleeping {wait:.2f}s (rpm={self.rpm})")
            await asyncio.sleep(wait)
        self._last_call_time = time.time()

    async def analyze_parameter(
        self,
        symbol: str,
        parameter: str,
        guidelines: str,
        documents=None,
        web_search=False,
        web_sources=None,
        source="",
    ):
        logger.info(f"Analyzing '{parameter}' for {symbol} (web_search={web_search}, web_sources={web_sources})")

        # All tools always available
        tools = list(TOOL_DEFS.values())

        # Build handler map — all tools always available
        handlers = {
            # A. Discovery
            "check_api_health": tools_module.check_api_health,
            "list_data_sources": tools_module.list_data_sources,
            "list_supported_countries": tools_module.list_supported_countries,
            # B. Stock Data
            "fetch_corporate_info": tools_module.fetch_corporate_info,
            "fetch_shareholding_pattern": tools_module.fetch_shareholding_pattern,
            "fetch_equity_announcements": tools_module.fetch_equity_announcements,
            "fetch_sme_announcements": tools_module.fetch_sme_announcements,
            "fetch_annual_reports": tools_module.fetch_annual_reports,
            "fetch_event_calendar": tools_module.fetch_event_calendar,
            "fetch_quarterly_results": tools_module.fetch_quarterly_results,
            "fetch_annual_results": tools_module.fetch_annual_results,
            "fetch_integrated_filings": tools_module.fetch_integrated_filings,
            # C. Financial Analysis
            "get_stock_data_status": tools_module.get_stock_data_status,
            "get_financial_metrics": tools_module.get_financial_metrics,
            "list_available_metrics": tools_module.list_available_metrics,
            "list_available_ratios": tools_module.list_available_ratios,
            "compute_financial_ratios": tools_module.compute_financial_ratios,
            # D. PDF
            "read_pdf_document": tools_module.read_pdf_document,
            # E. Market Reference
            "list_industries": tools_module.list_industries,
            "list_sectors": tools_module.list_sectors,
            "list_market_indices": tools_module.list_market_indices,
            "list_web_sources": tools_module.list_web_sources,
            # F. Web Sources
            "fetch_web_source_data": tools_module.fetch_web_source_data,
            # G. Mutual Fund
            "list_mutual_fund_categories": tools_module.list_mutual_fund_categories,
            "get_mutual_fund_data": tools_module.get_mutual_fund_data,
            # H. Macro & News
            "list_macro_indicators": tools_module.list_macro_indicators,
            "get_macro_data": tools_module.get_macro_data,
            "list_news_sources": tools_module.list_news_sources,
            "search_news": tools_module.search_news,
            # I. Composite
            "read_latest_transcript": tools_module.read_latest_transcript,
            "read_latest_presentation": tools_module.read_latest_presentation,
            "search_company_documents": tools_module.search_company_documents,
            "read_annual_report": tools_module.read_annual_report,
            "get_stock_overview": tools_module.get_stock_overview,
        }

        prompt = QUALITATIVE_PROMPT.format(
            symbol=symbol,
            parameter=parameter,
            guidelines=guidelines,
        )

        if documents:
            docs_str = "\n".join(f"- {d}" for d in documents)
            prompt += (
                f"\n\nAVAILABLE DOCUMENTS:\n{docs_str}\n"
                f"Use the `read_pdf_document` tool with the exact URL from this list. "
                f"Do not fabricate or guess document URLs."
            )

        messages = [{"role": "user", "content": prompt}]
        tool_calls_record = []

        max_turns = 10
        kwargs = {"model": self.model, "messages": messages, "tools": tools, "temperature": 0.1}
        if self.api_key:
            kwargs["api_key"] = self.api_key

        for turn in range(max_turns):
            try:
                await self._rate_limit()
                response = await litellm.acompletion(**kwargs)
            except Exception as e:
                logger.error(f"LLM call failed on turn {turn}: {e}")
                return {"analysis": f"LLM analysis failed: {str(e)}", "score": 50.0, "error": str(e), "tool_calls": tool_calls_record}

            msg = response.choices[0].message
            finish = response.choices[0].finish_reason

            if finish == "tool_calls" and msg.tool_calls:
                messages.append(msg.model_dump())
                for tc in msg.tool_calls:
                    func_name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                    except json.JSONDecodeError:
                        args = {}

                    handler = handlers.get(func_name)
                    success = False
                    elapsed = 0.0
                    if not handler:
                        result = f"Unknown tool: {func_name}"
                        logger.warning(f"[ToolCall] {func_name} — not found in handler map")
                    else:
                        t0 = time.time()
                        try:
                            coro_or_val = handler(**args)
                            if asyncio.iscoroutine(coro_or_val):
                                result = await coro_or_val
                            else:
                                result = coro_or_val
                            success = True
                        except Exception as e:
                            logger.warning(f"[ToolCall] {func_name} — exception: {e}")
                            result = f"Error executing {func_name}: {str(e)}"

                        elapsed = time.time() - t0
                        data_len = len(str(result))
                        status = "OK" if success else "FAIL"
                        logger.info(
                            f"[ToolCall] {func_name} args={args} → {status} "
                            f"({data_len} chars, {elapsed:.2f}s)"
                        )

                    if success and isinstance(result, str) and result.startswith("Error:"):
                        success = False

                    tool_calls_record.append({
                        "tool_name": func_name,
                        "args": args,
                        "result": str(result)[:5000],
                        "status": "OK" if success else "FAIL",
                        "duration": round(elapsed, 2),
                        "error": None if success else result,
                    })

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": (f"[TOOL FAILED: {func_name}]\n" if not success else "") + str(result)[:30000],
                    })
            else:
                content = msg.content or ""
                score_match = re.search(r"FINAL_SCORE:\s*(\d+)", content)
                if score_match:
                    score = float(score_match.group(1))
                    return {"analysis": content, "score": min(score, 100.0), "tool_calls": tool_calls_record}
                return {"analysis": content, "score": 50.0, "error": "FINAL_SCORE not found in LLM response", "tool_calls": tool_calls_record}

        return {
            "analysis": "Analysis did not complete within the maximum number of tool call turns.",
            "score": 50.0,
            "error": "Max tool-call turns reached",
            "tool_calls": tool_calls_record,
        }
