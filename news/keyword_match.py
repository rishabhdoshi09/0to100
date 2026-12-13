"""Native (no language model) news lookup for one symbol: substring match over the news stream.

Split out of ``news/semantic_index.py`` (13 Dec 2026, P6 LLM-path isolation). The canonical desk path
(product.stock_workspace -> screener.engine -> ml.ensemble_signal -> ml.xgboost_signal) used
``SemanticNewsIndex().search``, which embeds the query with OpenAI whenever OPENAI_API_KEY and Qdrant
are configured. Without them it already fell back to this exact keyword match, so hosts with no
OpenAI key behave identically.
"""
from __future__ import annotations

from typing import Any, Dict, List


def articles_for_symbol(symbol: str, top_k: int = 8) -> List[Dict[str, Any]]:
    """Articles whose headline or summary names the symbol (else the latest few); [] on any failure."""
    try:
        from news.fetcher import NewsFetcher
        articles = NewsFetcher().fetch_all()
        sym_lower = symbol.lower()
        relevant = [
            a.to_dict() for a in articles
            if sym_lower in a.headline.lower() or sym_lower in a.summary.lower()
        ]
        return relevant[:top_k] if relevant else [a.to_dict() for a in articles[:top_k]]
    except Exception:
        return []
