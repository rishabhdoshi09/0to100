"""attribution.formation drops book names that have no realised outcome (diagnostics.compute charges them the
worst outcome instead): a suspended / delisted book name silently improves book_gross and the luck percentile."""
import numpy as np, pandas as pd
from research.prospective import attribution as A
rng = np.random.default_rng(1); n = 200
idx = [f"INE{i:04d}" for i in range(n)]
gross = pd.Series(rng.normal(0, 0.05, n), index=idx)
E = pd.DataFrame({"beta": rng.normal(1, .3, n), "vol": rng.normal(.02, .005, n)}, index=idx)
rank = pd.Series(rng.normal(size=n), index=idx)
book = idx[:5]
full = A.formation(gross, 0.0, E, {"X": rank}, "X", book)
g2 = gross.drop(book[0])                                   # the first book name has no outcome (suspended)
miss = A.formation(g2, 0.0, E, {"X": rank}, "X", book)
print("book_gross all 5:", round(full["book_gross"], 5), "| first name missing ->", round(miss["book_gross"], 5),
      "(mean of the remaining 4; the missing name's", round(gross[book[0]], 5), "is simply gone)")
