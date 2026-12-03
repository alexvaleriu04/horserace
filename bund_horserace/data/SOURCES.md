# Data sources – Bund Forecasting Horserace

All files in data/raw are exactly as downloaded and are never edited.
Sample used in the project: January 2012 – November 2026 (cut in data.py, not in these files).

| File | Source | Series ID | URL | Units | Downloaded (UTC) | Notes |
|---|---|---|---|---|---|---|
| bbk_bund10y.csv | Deutsche Bundesbank | BBSIS.D.I.ZAR.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A | https://www.bundesbank.de/en/statistics/money-and-capital-markets/interest-rates-and-yields/daily-term-structure-on-listed-federal-securities-651570 | % p.a. | 02/12/2026 11:24 | Target. Yields derived from the term structure, annual coupon payments, 10.0 years residual maturity, daily |
| bbk_bund2y.csv | Deutsche Bundesbank | BBSIS.D.I.ZAR.ZI.EUR.S1311.B.A604.R02XX.R.A.A._Z._Z.A | same page as above | % p.a. | 02/12/2026 11:27 | X2. Same variant as target, 2.0 years |
| fred_DGS10.csv | FRED (U.S. Treasury) | DGS10 | https://fred.stlouisfed.org/series/DGS10 | % | 02/11/2026 11:29 | X1. Quotes taken at about 3:30 PM New York time. Treasury changed its curve method on 6 Dec 2021. Missing days shown as "." |
| ecb_yc_all_10y.csv | ECB Data Portal | YC.B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y | https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y?format=csvdata | % p.a. | 02/12/2026 11:44 | X3 (part 1). All euro area central government issuers, 10y spot rate. Euro area changing composition |
| ecb_yc_aaa_10y.csv | ECB Data Portal | YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y | https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y?format=csvdata | % p.a. | 02/12/2026 11:47 | X3 (part 2). AAA-rated issuers only; the AAA set changes with ratings |
| fred_VIXCLS.csv | FRED (Cboe) | VIXCLS | https://fred.stlouisfed.org/series/VIXCLS | index points | 02/12/2026 11:36 | X4. Missing days shown as "." |
| fred_DCOILBRENTEU.csv | FRED (U.S. EIA) | DCOILBRENTEU | https://fred.stlouisfed.org/series/DCOILBRENTEU | US$ per barrel | 02/12/2026 11:40 | X5. Missing days shown as "." |
| ecb_meetings.csv | ECB website (compiled) | – | https://www.ecb.europa.eu/press/govcdec/mopo/html/index.en.html (each row lists its own source page) | date, 0/1 | 02/12/2026 12:25 | X6. Monetary policy decision dates, Jan 2012 – Nov 2026: 131 scheduled (scheduled = 1) and 1 unscheduled, 18 Mar 2020 PEPP (scheduled = 0, excluded from the dummy). Compiled from the ECB pages because the ECB offers no downloadable file |