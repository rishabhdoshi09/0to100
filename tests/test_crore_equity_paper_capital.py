"""Owner 2026-12-03: equity and F&O paper books size on the same Rs 1 crore account capital."""
from __future__ import annotations


def test_fresh_equity_forward_book_uses_the_account_capital(monkeypatch):
    from config import settings
    from research.auto_research.paper_autonomy import PaperAutonomyManager

    monkeypatch.setattr(settings, "trading_capital", 10_000_000.0)
    assert PaperAutonomyManager().book.capital == 10_000_000.0


def test_restored_book_keeps_its_own_recorded_capital(monkeypatch):
    """Accounting is never silently rebased: a persisted book keeps the capital it was opened with."""
    from config import settings
    from research.auto_research.paper_autonomy import PaperAutonomyManager

    monkeypatch.setattr(settings, "trading_capital", 10_000_000.0)
    book = PaperAutonomyManager().book
    snap = {"capital": 100_000.0, "realized_pnl": 0.0, "equity_curve": [100_000.0], "closed": [], "open": []}
    book.restore(snap)
    assert book.capital == 100_000.0


def test_equity_sizing_on_a_crore_respects_one_percent_ten_percent_and_five_percent(monkeypatch):
    from config import settings
    from research.auto_research.paper_autonomy import PaperAutonomyManager

    monkeypatch.setattr(settings, "trading_capital", 10_000_000.0)
    book = PaperAutonomyManager().book
    wide = book.open_position("s", "AAA", 100.0, 95.0, 120.0, "2026-12-01", 10)
    assert wide is not None and wide.risk_amount <= 100_000.0 + 1e-6
    assert wide.qty * wide.entry_price <= 1_000_000.0 + 1e-6          # 10% name cap binds first
    tight = [book.open_position("s", f"B{i}", 100.0, 80.0, 140.0, "2026-12-01", 10) for i in range(4)]
    assert book.open_risk() <= 500_000.0 + 1e-6                          # 5% aggregate open risk
    assert any(t is None for t in tight) or book.open_risk() <= 500_000.0
