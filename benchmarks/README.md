# Offline benchmark protocol

Run `python benchmarks/fetch_data.py` once. It reads only the named data members of pinned public PyPI wheels and checks archive hashes and locked CSV digests. Wheels are never installed. On the development machine `python3 benchmarks/fetch_data.py --installed` reproduces the cache from the same local distributions without network access. The library never imports this script. Keep the cache private to the benchmark environment and respect upstream data terms. Remove cached files to free space after testing.

The four original bundled sets use their existing tasks, including the 400-row Digits subset. Thirteen extra datasets are normalized into CSV.

| Source | Task |
|---|---|
| scikit-learn 1.6.0, OpenML fixtures 561, 62 and 40675 | CPU performance, Zoo mammal status excluding animal names and milk, Glass binary class |
| OpenML fixtures 42585, 40945 and 292 | Penguin species, Titanic survival excluding names, tickets, cabins and rescue information, Australian credit label on the available 85-row subset |
| scikit-learn bundled data | Wisconsin diagnostic breast cancer class and Linnerud weight from exercises (only 20 rows) |
| Plotly 6.7.0 | Tips, country life expectancy in 2007, car hours from location and peak hour, Montreal Joly votes from two other candidates' vote counts |
| Gensim 4.4.0 | Pang and Lee review polarity sample, 200 rows, label prefix removed |

These are retrospective predictions with shuffled splits. Election is a cross-sectional association task. Titanic households and other correlated observations can share partitions. Tiny sets give particularly uncertain estimates. No clinical, credit or prospective use is implied.

The eight synthetic tasks retain v0.6 generators to measure regressions under noise, imbalance, sparsity, missingness and mixed inputs. Tickets is a deliberately simple legacy control with two phrases generated from a noisy outcome. Exclude it from evidence of language generalization. Reviews tests text on observed data.

The regression gate uses the sign of paired seed differences with two-sided 95% t intervals and exits 2 on a clear loss. A tie means insufficient evidence to distinguish scores. See the release report for commands and limitations.
