# -*- coding: utf-8 -*-
"""
Coleta anual (2022-2024) para 25 companhias BR (amostra do Artigo 1) via Yahoo Finance:
- Patrimônio Líquido (PL)
- Lucro Líquido
- Imobilizado Líquido (PP&E)
- Intangível Líquido
- Valor de Mercado (último pregão do ano * ações em circulação)
Salva em: artigo1_br_2022_2024_completo.csv
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import yfinance as yf

INICIO = "2022-01-01"
FIM    = "2024-12-31"

# 25 empresas BR do artigo (peso >1% no IBOV em nov/2023) — sufixo .SA
TICKERS = [
    "ABEV3.SA","B3SA3.SA","BBAS3.SA","BBDC4.SA","BBSE3.SA","BPAC11.SA",
    "ELET3.SA","EQTL3.SA","GGBR4.SA","ITSA4.SA","ITUB4.SA","JBSS3.SA",
    "PETR3.SA","PETR4.SA","PRIO3.SA","RADL3.SA","RAIL3.SA","RDOR3.SA",
    "RENT3.SA","SBSP3.SA","SUZB3.SA","UGPA3.SA","VALE3.SA","VBBR3.SA","WEGE3.SA",
]

# aliases para aumentar a robustez dos nomes retornados pelo Yahoo
ALIASES = {
    "equity": [
        "Total Stockholder Equity","Stockholders Equity",
        "Total Equity Gross Minority Interest","Total Equity",
        "Total shareholders equity",
    ],
    "net_income": [
        "Net Income","Net Income Common Stockholders",
        "Net Income From Continuing & Discontinued Operation",
        "Net Income From Continuing Operation Net Minority Interest",
    ],
    "ppe_net": [
        "Property Plant Equipment","Property Plant Equipment Net",
        "Net Property Plant And Equipment","Net PPE",
    ],
    "intangibles_net": [
        "Intangible Assets","Intangible Assets Net Excluding Goodwill",
        "Intangibles","Other Intangible Assets",
    ],
}

# mapeamento para nomes de colunas em português
RENAME_PT = {
    "year": "Ano",
    "ticker": "Ticker",
    "country": "País",
    "currency_price": "Moeda_Preço",
    "currency_financials": "Moeda_DFs",
    "equity": "Patrimônio_Líquido",
    "net_income": "Lucro_Líquido",
    "ppe_net": "Imobilizado_Líquido",
    "intangibles_net": "Intangível_Líquido",
    "market_cap": "Valor_de_Mercado",
}

def pick_first_available(df: pd.DataFrame, aliases: list) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype="float64")
    for a in aliases:
        if a in df.index:
            return df.loc[a]
    lower_map = {idx.lower(): idx for idx in df.index}
    for a in aliases:
        if a.lower() in lower_map:
            return df.loc[lower_map[a.lower()]]
    return pd.Series(dtype="float64")

def to_year_series(row: pd.Series, name: str) -> pd.Series:
    if row.empty:
        return pd.Series(dtype="float64", name=name)
    s = row.copy()
    s.index = pd.to_datetime(s.index).year
    s.name = name
    return s.groupby(level=0).last()

def extrair_demonstracoes_anuais(tkr: yf.Ticker) -> pd.DataFrame:
    bs = tkr.balance_sheet
    dre = tkr.financials

    equity = to_year_series(pick_first_available(bs, ALIASES["equity"]), "equity")
    ppe    = to_year_series(pick_first_available(bs, ALIASES["ppe_net"]), "ppe_net")
    inta   = to_year_series(pick_first_available(bs, ALIASES["intangibles_net"]), "intangibles_net")
    ni     = to_year_series(pick_first_available(dre, ALIASES["net_income"]), "net_income")

    return pd.concat([equity, ni, ppe, inta], axis=1).sort_index()

def ultimo_valor_do_ano(series: pd.Series, ano: int):
    s = series[series.index.year == ano]
    if s.empty:
        return None, np.nan
    ts = s.index.max()
    return ts, float(s.loc[ts])

def market_cap_por_ano(tkr: yf.Ticker, inicio=INICIO, fim=FIM) -> pd.Series:
    hist = tkr.history(start=inicio, end=fim, interval="1d")
    if hist.empty or "Close" not in hist.columns:
        return pd.Series(dtype="float64", name="market_cap")
    close = hist["Close"]

    try:
        shares = tkr.get_shares_full(start=inicio, end=fim)  # pode ser esparso
    except Exception:
        shares = pd.Series(dtype="float64")

    fallback_shares = tkr.fast_info.get("shares_outstanding") or tkr.info.get("sharesOutstanding")

    caps = {}
    for ano in [2022, 2023, 2024]:
        ts, px = ultimo_valor_do_ano(close, ano)
        if ts is None or np.isnan(px):
            caps[ano] = np.nan
            continue
        sh = np.nan
        if isinstance(shares, pd.Series) and not shares.empty:
            s_sub = shares[shares.index <= ts]
            if not s_sub.empty:
                sh = float(s_sub.iloc[-1])
        if np.isnan(sh):
            sh = float(fallback_shares) if fallback_shares else np.nan
        caps[ano] = px * sh if (not np.isnan(px) and not np.isnan(sh)) else np.nan
    return pd.Series(caps, name="market_cap")

def coletar_empresa(ticker: str) -> pd.DataFrame:
    tkr = yf.Ticker(ticker)
    stm = extrair_demonstracoes_anuais(tkr)
    mcap = market_cap_por_ano(tkr, inicio=INICIO, fim=FIM)

    currency_price = tkr.fast_info.get("currency") or tkr.info.get("currency")
    financial_currency = tkr.info.get("financialCurrency")

    anos = [2022, 2023, 2024]
    df = pd.DataFrame(index=anos)
    df = df.join(stm, how="left")
    df = df.join(mcap, how="left")

    df["ticker"] = ticker
    df["country"] = "BR"
    df["currency_price"] = currency_price
    df["currency_financials"] = financial_currency
    df.index.name = "year"
    return df.reset_index()

def main():
    frames = []
    for tk in TICKERS:
        print(f"Coletando {tk}...")
        try:
            frames.append(coletar_empresa(tk))
        except Exception as e:
            print(f"[AVISO] Falha em {tk}: {e}")
    out = pd.concat(frames, ignore_index=True)

    # normaliza tipos
    for col in ["equity","net_income","ppe_net","intangibles_net","market_cap"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # renomeia colunas para português
    out = out.rename(columns=RENAME_PT)

    # ordena
    out = out.sort_values(["Ticker","Ano"]).reset_index(drop=True)

    # salva
    arquivo = "artigo1_br_2022_2024_completo.csv"
    out.to_csv(arquivo, index=False, encoding="utf-8")
    print(f"Arquivo salvo: {arquivo}")
    print(out.head(15).to_string(index=False))

if __name__ == "__main__":
    main()
