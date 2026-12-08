# HW4 design

Lipi Singhal (U20230097)

## Data and cutoffs

I used all four 2025 quarters of holdings; the last report was filed on 27 February 2026, inside the cutoff. Each quarter before December is weighted by a further factor of 0.5.

The only outside data is EDGAR text, saved in `external.parquet`, one document per company:
- for a company that listed in 2025 or 2026, the last S-1/F-1 amendment filed before its IPO date;
- for an established company, the last 10-K or 20-F filed by 30 June 2025 (so it also works in my 2025 backtests).

I cut out about 900 words of the business overview and embedded it locally with bge-base, e5-large and all-mpnet (given revisions), averaging over 200-word chunks. The parquet also stores the SIC code and each document's form, date and URL. No model was asked about any company.

Every fitted step (PCA, SVD, ridge, standardising) only sees stocks trading by December 2025. A 2026 listing just has that map applied to its own prospectus, so nothing from 2026 affects other rows.

## How the vectors are built

Each block is normalised to length 1, so the cosine is roughly a weighted sum of block cosines, and each block can do its own job.

**d1–d9 (business).** I join the three embeddings, subtract the mean over trading stocks and keep 9 principal components. Every stock gets these from its own text; an investor gets the average of the stocks it holds, so it sits near companies resembling its portfolio.

**d10–d15 (holding patterns).** A rank-6 SVD of the investor × stock matrix (decayed holding weight, plus 1 for a newly opened position). Investors get U√S, stocks V√S. A 2026 listing has no holdings, so a ridge regression (λ = 10) on trading stocks predicts these six numbers from its d1–d9.

**d16 (appetite for IPOs).** Stocks listed in 2025–26 get 1, established stocks 0. An investor gets 0.6 × z, where z sums two standardised scores:
- how often it bought the 2025 listings it could have bought (log rate, shrunk towards the average);
- the log share of its December 13F that is outside the 197 stocks, taken from `manager_info.csv`.

This moves keen IPO buyers up for every new listing (Test 1). In Test 2 it cancels exactly, so Test 2 depends only on d1–d15.

## How I tested it

I replayed the tests at earlier dates, fitting only on data public then:
- **A:** 17 Nov 2025, holdings to September; October–December listings scored at 31 December; Test 3 September→December. Closest to the real task (some IPO history visible), but only 6 listings.
- **B:** 15 Aug 2025, holdings to June; July–September listings scored at 30 September; Test 3 two quarters ahead.
- **C:** like B, with all 2025H2 listings scored at 31 December (21 listings).

Here the outside-197 share comes from each manager's 13F cover page for that quarter.

| Test 1 / 2 / 3 | A | B | C (T1/T2) |
|---|---|---|---|
| Holdings SVD only, text neighbours for new listings | .44/.70/.63 | .50/.65/.62 | – |
| Free investor vectors + text model, trained with logistic loss | .87/.74/.64 | .55/.67/.62 | – |
| Text only (16 PCs) | .71/.85/.63 | .69/.68/.60 | .66/.67 |
| Text + appetite (15+1) | .87/.86/.63 | .75/.68/.60 | .73/.68 |
| **Final (9+6+1)** | **.85/.87/.64** | **.76/.71/.61** | **.72/.70** |

What I learned:
- Holdings alone are near chance for new listings.
- Free investor parameters overfit the established stocks; tying investors to their holdings average carried over to IPOs much better.
- Appetite was the biggest Test 1 gain (0.05–0.15); the holdings block added 0.01–0.02 on Test 3.

Things that didn't help: SIC dummies (they drowned out the text), weighting by position size or rarity, a learned text projection instead of PCA (unstable), and extra weight on IPO holdings.

## Why 16 dimensions are split this way

Splits of 10+5, 9+6 and 8+7 were within about 0.01, inside the noise. Below about 8 text dimensions Test 2 drops; nine components keep 41% of the text variance, enough to separate sectors. More than 6 holdings dimensions made the ridge predictions for new listings noisier without helping Test 3. Appetite needs one number. No setting moved the average by more than 0.02, so I kept the simplest version that was never clearly worse rather than the best run on six listings.

## Limitations

Test 1 rests on 6–21 listings, so these AUCs could be off by about 0.05. Very large 2026 listings (SpaceX, Cerebras) may attract generalist funds, which d16 ranks low.
