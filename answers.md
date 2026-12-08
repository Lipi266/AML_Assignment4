GitHub: https://github.com/Lipi266/AML_Assignment4
Commit: <commit hash>

Lipi Singhal (U20230097)

**1.** AUC only asks whether a holder scored higher than a non-holder, so any increasing transform of the cosine keeps every comparison and gives the same AUC. A statistic that uses the values is the Brier score (or log-loss) of a calibrated probability, e.g. sigmoid(a·cos + b). It shows whether investors given 30% actually buy about 30% of the time, which matters when deciding how many investors to call. It can mislead here because holdings are rare, so predicting "almost nobody buys" already scores well. The calibration is also fitted on 2025 and may not hold in 2026.

**2.** I didn't optimise a single loss. Each block is a closed-form least-squares step:
- text: PCA minimising ||X − μ − ZWᵀ||² with 9 components; an investor is the weighted mean Σ w_is z_s / Σ w_is of the stocks it holds;
- holdings: rank-6 SVD minimising ||B − PQᵀ||², with B the decayed holding indicator plus new positions;
- new listings: ridge, min over G of ||Q − ZG||² + 10||G||².

A missing holding counts as 0, as if rejected, when really we just don't know. Sixteen dimensions lose finer industry detail, position sizes and investor-specific quirks.

**3.** Yes, it could do well on Test 1. If every stock has the same vector v, Test 1 ranks investors by cos(u_i, v), which works as a single "likes IPOs" score. IPO appetite varies a lot: in my backtests, investor-only signals alone reached AUC 0.64–0.86. Test 2 would score exactly 0.5, because cos(i,A) + cos(j,B) equals cos(i,B) + cos(j,A), so every comparison ties. A high Test 1 score can therefore come from finding active IPO buyers rather than from matching companies to investors. Test 2 is the better check of fit.

**4.**
- *Block trades and follow-on offerings.* When a large holder sells, the bank could call investors whose vectors are close to the stock but who don't own it yet. I'd want hit rates from past block trades first, and to know whether fit still matters after price and liquidity.
- *Investor relations for a listed company.* The space can find investors similar to current shareholders, and peer companies. I'd want evidence that targeted investors bought more often than a random comparison group, and that neighbours stay stable across quarters.

**5.** First, 13F only shows US long positions at quarter-end. Shorts, hedges, foreign listings, trades within the quarter and confidential positions are missing. Second, a position can reflect a constraint rather than a preference: tracking a benchmark, a client mandate, how IPO shares were allocated, or one leg of an arbitrage or hedge. Tiny positions can also exaggerate interest. Better evidence would be IPO order books and allocation records, or roadshow meeting requests, compared with later holdings. One test: do high-scoring investors who got no allocation buy the stock afterwards?

**6.** The advantage would mostly disappear. Everyone would use the same public 13F data and similar methods, so the edge would move to private data such as order books, meeting notes and past allocations. Every bank would contact the same high-fit investors, who would become more selective, and allocations would get crowded. Companies might pick banks for access to investors others don't reach. Investors who don't fit past patterns, such as new funds, would be overlooked, and today's holders would keep defining tomorrow's targets. Some investors might even change how they file to avoid being targeted.
