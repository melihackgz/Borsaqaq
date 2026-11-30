import pytest
from strategy.fundamental import classify_bist_sector, compute_fundamental_score, normalize_debt_to_equity


# --- Madde 2: sector + industry birlikte ---
@pytest.mark.parametrize("sector,industry,expected", [
    ("Financial Services", "Banks - Regional", "FINANS"),          # Yahoo'nun bankaya verdiği gerçek kombinasyon
    ("Financial Services", "Banks - Diversified", "FINANS"),
    ("Financial Services", "", "FINANS"),                          # industry boşken sector tek başına yeter
    ("Financial Services", "Insurance - Life", "FINANS"),
    ("Financial Services", "Insurance—Property & Casualty", "FINANS"),
    ("Financial Services", "Capital Markets", "FINANS"),
    ("Real Estate", "Real Estate - Development", "GYO"),
    ("Real Estate", "REIT - Diversified", "GYO"),
    ("Industrials", "Conglomerates", "HOLDING"),                   # sector sanayi görünür, industry holding
    ("Financial Services", "Financial Conglomerates", "HOLDING"),  # finans değil holding
    ("Industrials", "Aerospace & Defense", "SANAYI"),
    ("Basic Materials", "Steel", "SANAYI"),
    ("Industrials", "Rental & Leasing Services", "SANAYI"),        # 'leasing' kelimesi tek başına finans yapmaz
    ("Consumer Defensive", "Grocery Stores", "SANAYI"),
    ("Bankalar", None, "FINANS"),                                   # Türkçe (İş Yatırım) sektör adları
    ("SİGORTA", None, "FINANS"),
    ("Gayrimenkul Yatırım Ortaklığı", None, "GYO"),
    ("Holding ve Yatırım", None, "HOLDING"),
    ("ARACI KURUMLAR", None, "FINANS"),
    (None, None, "SANAYI"),
    ("", "", "SANAYI"),
])
def test_classify_bist_sector(sector, industry, expected):
    assert classify_bist_sector(sector, industry) == expected


def test_bank_with_yahoo_sector_and_industry_uses_finans_rules():
    info = {
        "sector": "Financial Services", "industry": "Banks - Regional", "_source": "Yahoo Finance",
        "trailingPE": 5.0, "priceToBook": 1.2, "returnOnEquity": 0.40, "earningsGrowth": 0.30,
        "debtToEquity": 900.0,   # Bankada D/E anlamsızdır; FINANS kural setinde puanlanmamalı
    }
    score, mx, rows, sec_type = compute_fundamental_score(info)
    assert sec_type == "FINANS"
    assert score == 100 and mx == 100
    assert not any("Borç" in name for name, *_ in rows)


# --- Madde 3: D/E kaynağa göre normalize ---
def test_yahoo_de_is_always_percent_even_when_small():
    assert normalize_debt_to_equity(8.0, "Yahoo Finance") == pytest.approx(0.08)   # eski sezgi bunu 8.00x okurdu
    assert normalize_debt_to_equity(140.0, "Yahoo Finance") == pytest.approx(1.40)
    assert normalize_debt_to_equity(0.5, "Yahoo Finance") == pytest.approx(0.005)


def test_isyatirim_de_is_taken_as_ratio():
    assert normalize_debt_to_equity(8.0, "İş Yatırım (DOĞRULANMADI Uç Nokta)") == pytest.approx(8.0)
    assert normalize_debt_to_equity(1.4, "İş Yatırım") == pytest.approx(1.4)


@pytest.mark.parametrize("raw,source", [
    (140.0, None), (140.0, ""), (1.4, "Bilinmeyen Kaynak"),      # kaynak yoksa tahmin etme
    (None, "Yahoo Finance"), (-5.0, "Yahoo Finance"), (float("nan"), "Yahoo Finance"),
])
def test_de_returns_none_when_unscorable(raw, source):
    assert normalize_debt_to_equity(raw, source) is None


def test_industrial_de_scored_by_source_in_full_score():
    base = {"sector": "Industrials", "industry": "Steel", "trailingPE": 10, "priceToBook": 2.0,
            "returnOnEquity": 0.30, "profitMargins": 0.10, "earningsGrowth": 0.2}
    # Yahoo 8.0 => 0.08x (düşük borç) => D/E kriteri GEÇER
    s_y, _, rows_y, _ = compute_fundamental_score({**base, "debtToEquity": 8.0, "_source": "Yahoo Finance"})
    de_row = [r for r in rows_y if "Borç" in r[0]][0]
    assert de_row[1] == "0.08x" and de_row[3] is True and s_y == 100
    # Aynı sayı İş Yatırım'da 8.0x (yüksek borç) => D/E kriteri KALIR
    s_i, _, rows_i, _ = compute_fundamental_score({**base, "debtToEquity": 8.0, "_source": "İş Yatırım"})
    de_row_i = [r for r in rows_i if "Borç" in r[0]][0]
    assert de_row_i[1] == "8.00x" and de_row_i[3] is False and s_i < 100


def test_field_level_de_source_overrides_record_source():
    # İş Yatırım kaydına Yahoo'dan D/E karışmışsa (_dte_source=Yahoo) ölçek Yahoo'dur.
    info = {"sector": "Industrials", "industry": "Steel", "trailingPE": 10, "priceToBook": 2.0,
            "returnOnEquity": 0.30, "profitMargins": 0.10, "earningsGrowth": 0.2,
            "debtToEquity": 120.0, "_source": "İş Yatırım (DOĞRULANMADI Uç Nokta)", "_dte_source": "Yahoo Finance"}
    _, _, rows, _ = compute_fundamental_score(info)
    assert [r for r in rows if "Borç" in r[0]][0][1] == "1.20x"
