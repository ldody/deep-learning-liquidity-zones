# Which paths reach the zone quickly and directly?

Each cell gives zone / matched control. Reach includes crossings. Progress is mean maximum convergence. Speed and efficiency require both paths to arrive after minute one. Speed is in ticks per minute. All other outcomes are percentages. The screen requires 500 pairs, ten assets and all ten dates. Speed and efficiency rankings also require 100 paired multi-minute arrivals. These exploratory cutoffs do not guarantee precision.

Near means at or below historical median midpoint distance. Large and dense exceed historical medians. Leader means largest assigned volume in the book, including ties. Own deeper means greater total depth on the focal side. Rival flags concern nearby zones. Unblocked means no closer same-side zone. Interrupted means at least one missing overlap over three observed minutes. Unlisted conditions are unrestricted.

[Download all ranks](path_ranks.csv.gz) or [review the path definitions](FIRST_PASSAGE.md). Each metric has a raw and a control-adjusted rank within horizon. Overlapping groups share observations. Positive gaps on every metric are descriptive and selected after examining the data. Speed depends on distance and time. Conditioning on both arrivals excludes unsuccessful paths.

## Global results across horizons

All matched pairs with complete candle follow-up enter reach and maximum progress. Multi counts pairs where both paths reached or crossed after minute one and within the horizon. A one-step path has 100% efficiency by construction. No eligible pairs means Multi is zero. Small sample means 1 to 99 such pairs. These estimates are shown for context and excluded from speed and efficiency rankings.

| Minutes | Assets | Pairs | Multi | Reach (%) | Progress (%) | Speed (ticks/min) | Efficiency (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39 | 380,216 | 0 | 6.29 / 6.45 | 15.86 / 16.22 | No eligible pairs | No eligible pairs |
| 5 | 39 | 341,893 | 5,645 | 13.41 / 13.64 | 31.45 / 31.78 | 3.02 / 3.02 | 73.84 / 74.18 |
| 15 | 39 | 288,446 | 21,994 | 22.73 / 23.08 | 45.26 / 45.61 | 2.62 / 2.63 | 60.40 / 60.49 |
| 30 | 37 | 244,410 | 36,190 | 30.66 / 31.10 | 54.40 / 54.72 | 2.20 / 2.23 | 50.25 / 50.70 |
| 60 | 35 | 176,805 | 43,263 | 40.17 / 40.56 | 63.48 / 63.81 | 1.84 / 1.89 | 41.17 / 42.04 |

Displayed leaderboards collapse identical counts and outcome profiles. The downloadable table retains every filter and ties.

## 15 minutes

1,096 of 22,467 eligible groups have positive gaps on all four measures.

### Nearby leaders on the deeper side

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, own deeper, leader | 9,492 | 1,421 | 69.51 / 69.17 | 80.12 / 80.23 | 1.59 / 1.69 | 54.49 / 57.32 |

### Highest reach among groups with four positive gaps

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, other or tied, unblocked, same rival | 3,875 | 335 | 88.52 / 88.36 | 91.84 / 91.65 | 1.42 / 1.33 | 47.46 / 46.90 |
| low density, other or tied, unblocked, same rival, opposite rival | 3,753 | 323 | 88.44 / 88.22 | 91.85 / 91.57 | 1.45 / 1.35 | 47.36 / 47.06 |
| near, large, persistent, other or tied, high volatility, leader, unblocked, opposite rival | 895 | 137 | 85.14 / 83.46 | 90.25 / 88.74 | 1.43 / 1.29 | 56.25 / 53.65 |
| near, large, persistent, other or tied, high volatility, leader, unblocked | 939 | 146 | 84.98 / 84.03 | 90.17 / 89.08 | 1.42 / 1.28 | 56.06 / 53.26 |
| near, persistent, other or tied, high volatility, leader, unblocked, opposite rival | 898 | 137 | 84.86 / 83.52 | 90.02 / 88.78 | 1.43 / 1.29 | 56.25 / 53.65 |

### Reach leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| other or tied, high volatility, leader, unblocked, same rival, opposite rival | 1,169 | 92 | 91.27 / 90.76 | 93.64 / 93.07 | 1.28 / 1.16 (small sample) | 49.45 / 47.79 (small sample) |
| large, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 1,162 | 89 | 91.22 / 90.71 | 93.61 / 93.03 | 1.26 / 1.14 (small sample) | 49.33 / 47.92 (small sample) |
| other or tied, high volatility, leader, unblocked, same rival | 1,214 | 97 | 91.10 / 90.86 | 93.52 / 93.08 | 1.26 / 1.17 (small sample) | 49.30 / 48.27 (small sample) |

### Largest excess in reach

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, interrupted, own deeper, low volatility, leader, unblocked, no same rival | 576 | 85 | 77.95 / 70.83 | 84.78 / 81.15 | 1.15 / 1.36 (small sample) | 52.58 / 58.60 (small sample) |
| low density, interrupted, own deeper, low volatility, leader, no same rival | 593 | 87 | 76.22 / 69.14 | 83.58 / 79.82 | 1.19 / 1.47 (small sample) | 53.00 / 59.19 (small sample) |
| near, low density, interrupted, own deeper, low volatility, leader, no same rival | 571 | 84 | 78.28 / 71.28 | 84.90 / 81.26 | 1.15 / 1.30 (small sample) | 52.87 / 58.11 (small sample) |

### Progress leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| other or tied, high volatility, leader, unblocked, same rival, opposite rival | 1,169 | 92 | 91.27 / 90.76 | 93.64 / 93.07 | 1.28 / 1.16 (small sample) | 49.45 / 47.79 (small sample) |
| large, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 1,162 | 89 | 91.22 / 90.71 | 93.61 / 93.03 | 1.26 / 1.14 (small sample) | 49.33 / 47.92 (small sample) |
| interrupted, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 823 | 60 | 91.01 / 90.52 | 93.59 / 93.00 | 1.40 / 1.21 (small sample) | 50.50 / 48.47 (small sample) |

### Largest excess in progress

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| small, own deeper, leader | 549 | 68 | 34.06 / 29.33 | 56.40 / 50.28 | 1.87 / 1.85 (small sample) | 52.69 / 56.91 (small sample) |
| far, small, dense, low volatility, unblocked, opposite rival | 534 | 41 | 19.10 / 15.92 | 51.30 / 45.49 | 2.63 / 2.86 (small sample) | 71.55 / 72.85 (small sample) |
| far, small, dense, low volatility, unblocked | 562 | 45 | 19.40 / 16.37 | 51.39 / 45.65 | 2.81 / 3.00 (small sample) | 71.17 / 72.91 (small sample) |

### Speed leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| nonleader, intervening, no same rival | 4,980 | 110 | 4.56 / 4.72 | 27.88 / 27.12 | 7.80 / 8.04 | 67.59 / 71.47 |
| intervening, no same rival | 5,778 | 120 | 4.40 / 4.59 | 27.73 / 27.31 | 7.65 / 7.78 | 67.80 / 70.74 |
| far, small, dense, interrupted, high volatility, nonleader, intervening, no opposite rival | 1,540 | 113 | 16.04 / 15.58 | 42.37 / 41.86 | 7.55 / 7.27 | 65.51 / 63.02 |

### Largest excess in speed

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| far, dense, other or tied, nonleader, no same rival, opposite rival | 1,236 | 114 | 18.12 / 19.34 | 43.86 / 43.11 | 4.80 / 3.63 | 70.16 / 66.66 |
| far, other or tied, high volatility, no same rival, opposite rival | 1,432 | 105 | 16.20 / 15.99 | 41.17 / 40.12 | 5.31 / 4.15 | 63.70 / 63.06 |
| far, interrupted, other or tied, nonleader, no same rival, opposite rival | 1,328 | 111 | 17.39 / 17.70 | 43.02 / 41.51 | 4.81 / 3.73 | 67.60 / 66.79 |

### Efficiency leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| far, large, interrupted, high volatility, leader, same rival, opposite rival | 1,503 | 101 | 12.04 / 15.30 | 34.48 / 39.94 | 3.97 / 4.43 | 71.84 / 65.70 |
| far, small, dense, persistent, low volatility, nonleader | 10,687 | 107 | 2.43 / 2.69 | 24.68 / 24.94 | 2.39 / 2.66 | 71.83 / 70.51 |
| far, interrupted, high volatility, leader, same rival, opposite rival | 1,581 | 106 | 12.14 / 15.31 | 35.04 / 40.15 | 3.89 / 4.30 | 71.64 / 64.75 |

### Largest excess in efficiency

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| large, other or tied, unblocked, no opposite rival | 659 | 109 | 81.34 / 82.85 | 87.40 / 89.04 | 1.58 / 1.25 | 57.56 / 44.23 |
| near, large, other or tied, unblocked, no opposite rival | 629 | 106 | 82.83 / 85.21 | 88.25 / 90.38 | 1.52 / 1.23 | 57.21 / 43.93 |
| large, dense, persistent, other or tied, low volatility, nonleader, no same rival | 583 | 125 | 59.86 / 62.61 | 74.84 / 76.09 | 1.44 / 1.30 | 63.84 / 51.19 |

## 1 minutes

Multi-minute comparisons require longer follow-up.

### Nearby leaders on the deeper side

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, own deeper, leader | 12,629 | 0 | 34.45 / 34.51 | 45.53 / 47.50 | No eligible pairs | No eligible pairs |

### Reach leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 533 | 0 | 69.98 / 64.35 | 76.67 / 70.47 | No eligible pairs | No eligible pairs |
| large, low density, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 531 | 0 | 69.87 / 64.41 | 76.58 / 70.54 | No eligible pairs | No eligible pairs |
| large, low density, other or tied, high volatility, leader, unblocked, same rival | 555 | 0 | 69.55 / 64.32 | 76.30 / 70.35 | No eligible pairs | No eligible pairs |

### Largest excess in reach

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, interrupted, other or tied, leader, unblocked, same rival, opposite rival | 648 | 0 | 67.28 / 61.11 | 74.10 / 67.11 | No eligible pairs | No eligible pairs |
| large, low density, interrupted, other or tied, leader, unblocked, same rival, opposite rival | 647 | 0 | 67.23 / 61.21 | 74.06 / 67.21 | No eligible pairs | No eligible pairs |
| low density, interrupted, other or tied, leader, unblocked, same rival | 675 | 0 | 66.81 / 61.04 | 73.69 / 66.99 | No eligible pairs | No eligible pairs |

### Progress leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 533 | 0 | 69.98 / 64.35 | 76.67 / 70.47 | No eligible pairs | No eligible pairs |
| large, low density, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 531 | 0 | 69.87 / 64.41 | 76.58 / 70.54 | No eligible pairs | No eligible pairs |
| large, low density, other or tied, high volatility, leader, unblocked, same rival | 555 | 0 | 69.55 / 64.32 | 76.30 / 70.35 | No eligible pairs | No eligible pairs |

### Largest excess in progress

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, interrupted, other or tied, leader, unblocked, same rival, opposite rival | 648 | 0 | 67.28 / 61.11 | 74.10 / 67.11 | No eligible pairs | No eligible pairs |
| large, low density, interrupted, other or tied, leader, unblocked, same rival, opposite rival | 647 | 0 | 67.23 / 61.21 | 74.06 / 67.21 | No eligible pairs | No eligible pairs |
| low density, interrupted, other or tied, leader, unblocked, same rival | 675 | 0 | 66.81 / 61.04 | 73.69 / 66.99 | No eligible pairs | No eligible pairs |

## 5 minutes

631 of 12,711 eligible groups have positive gaps on all four measures.

### Nearby leaders on the deeper side

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, own deeper, leader | 11,399 | 570 | 54.96 / 54.89 | 68.05 / 69.11 | 1.72 / 1.80 | 64.28 / 66.94 |

### Highest reach among groups with four positive gaps

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, other or tied, high volatility, unblocked, same rival | 2,683 | 101 | 81.44 / 80.62 | 86.49 / 85.52 | 1.77 / 1.71 | 61.70 / 57.05 |
| low density, other or tied, unblocked, same rival | 4,581 | 178 | 80.07 / 78.76 | 85.17 / 83.97 | 1.58 / 1.47 | 60.13 / 57.01 |
| low density, interrupted, other or tied, unblocked, same rival | 3,574 | 148 | 80.05 / 78.57 | 85.30 / 83.77 | 1.60 / 1.49 | 60.76 / 57.84 |
| low density, other or tied, unblocked, same rival, opposite rival | 4,435 | 173 | 79.91 / 78.60 | 85.08 / 83.89 | 1.60 / 1.47 | 59.94 / 56.67 |
| low density, interrupted, other or tied, unblocked, same rival, opposite rival | 3,454 | 143 | 79.85 / 78.26 | 85.21 / 83.57 | 1.62 / 1.49 | 60.56 / 57.47 |

### Reach leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, other or tied, high volatility, leader, unblocked, same rival | 513 | 15 | 84.60 / 81.48 | 88.47 / 84.62 | 1.55 / 1.77 (small sample) | 63.38 / 78.33 (small sample) |
| low density, interrupted, high volatility, leader, unblocked, same rival | 1,159 | 34 | 84.56 / 81.45 | 87.92 / 85.95 | 1.16 / 1.54 (small sample) | 50.85 / 59.68 (small sample) |
| large, low density, interrupted, high volatility, leader, unblocked, same rival | 1,156 | 34 | 84.52 / 81.57 | 87.88 / 86.03 | 1.16 / 1.54 (small sample) | 50.85 / 59.68 (small sample) |

### Largest excess in reach

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, small, low density, own deeper, low volatility, no same rival, opposite rival | 809 | 44 | 44.75 / 39.18 | 61.73 / 59.16 | 1.31 / 1.39 (small sample) | 67.06 / 75.32 (small sample) |
| low density, interrupted, own deeper, low volatility, leader, no same rival | 756 | 46 | 64.55 / 58.99 | 73.33 / 70.26 | 1.02 / 1.23 (small sample) | 66.76 / 75.58 (small sample) |
| near, small, low density, own deeper, low volatility, no same rival | 831 | 45 | 45.01 / 39.47 | 61.84 / 59.32 | 1.30 / 1.38 (small sample) | 67.79 / 75.86 (small sample) |

### Progress leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| low density, other or tied, high volatility, leader, unblocked, same rival | 513 | 15 | 84.60 / 81.48 | 88.47 / 84.62 | 1.55 / 1.77 (small sample) | 63.38 / 78.33 (small sample) |
| large, low density, other or tied, high volatility, leader, unblocked, same rival | 510 | 15 | 84.51 / 81.57 | 88.40 / 84.73 | 1.55 / 1.77 (small sample) | 63.38 / 78.33 (small sample) |
| large, interrupted, other or tied, high volatility, leader, unblocked, same rival | 939 | 38 | 84.35 / 83.28 | 88.27 / 86.94 | 1.51 / 1.59 (small sample) | 62.54 / 66.91 (small sample) |

### Largest excess in progress

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| small, dense, own deeper, leader | 538 | 8 | 16.17 / 13.20 | 38.55 / 32.83 | 1.67 / 1.66 (small sample) | 72.44 / 86.77 (small sample) |
| far, large, low density, no same rival, opposite rival | 526 | 3 | 6.84 / 3.42 | 28.34 / 22.66 | 8.50 / 4.97 (small sample) | 85.51 / 88.46 (small sample) |
| small, own deeper, leader, opposite rival | 579 | 11 | 19.17 / 15.72 | 40.78 / 35.80 | 1.62 / 1.62 (small sample) | 79.96 / 82.04 (small sample) |

### Speed leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| far, small, dense, interrupted, high volatility, nonleader | 24,736 | 139 | 3.65 / 3.92 | 24.28 / 24.58 | 9.94 / 9.04 | 88.22 / 87.78 |
| far, small, dense, interrupted, high volatility | 24,889 | 140 | 3.66 / 3.93 | 24.35 / 24.62 | 9.89 / 9.00 | 88.08 / 87.80 |
| far, small, dense, interrupted, high volatility, intervening | 23,782 | 115 | 3.24 / 3.41 | 23.54 / 23.85 | 9.89 / 9.06 | 88.60 / 89.57 |

### Largest excess in speed

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| far, dense, interrupted, other or tied, nonleader | 24,489 | 107 | 3.04 / 3.19 | 22.44 / 22.16 | 7.84 / 6.86 | 86.76 / 86.94 |
| far, small, interrupted, other or tied, high volatility | 36,028 | 115 | 2.26 / 2.45 | 21.95 / 21.52 | 9.08 / 8.12 | 88.52 / 87.18 |
| far, small, interrupted, other or tied, high volatility, nonleader | 35,967 | 115 | 2.26 / 2.44 | 21.94 / 21.50 | 9.08 / 8.12 | 88.52 / 87.18 |

### Efficiency leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| far, small, dense, high volatility, same rival, opposite rival | 33,450 | 111 | 2.30 / 2.41 | 21.55 / 21.76 | 8.10 / 7.64 | 90.10 / 89.16 |
| far, small, dense, high volatility, nonleader, same rival, opposite rival | 33,345 | 111 | 2.31 / 2.41 | 21.54 / 21.76 | 8.10 / 7.64 | 90.10 / 89.16 |
| far, small, own deeper, high volatility, same rival, opposite rival | 42,799 | 100 | 1.66 / 1.70 | 19.52 / 20.04 | 8.24 / 8.42 | 90.02 / 89.97 |

### Largest excess in efficiency

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| large, dense, persistent, low volatility, no same rival | 2,525 | 124 | 38.26 / 38.85 | 53.52 / 54.32 | 1.51 / 1.42 | 74.43 / 64.58 |
| large, dense, persistent, low volatility, unblocked, no same rival | 2,283 | 124 | 42.31 / 42.97 | 58.28 / 59.11 | 1.51 / 1.42 | 74.43 / 64.58 |
| near, large, dense, persistent, low volatility, no same rival | 2,013 | 124 | 47.74 / 48.63 | 63.61 / 64.52 | 1.51 / 1.42 | 74.43 / 64.58 |

## 30 minutes

1,347 of 24,338 eligible groups have positive gaps on all four measures.

### Nearby leaders on the deeper side

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, own deeper, leader | 7,988 | 1,762 | 77.02 / 76.36 | 85.52 / 85.11 | 1.42 / 1.55 | 47.25 / 50.92 |

### Highest reach among groups with four positive gaps

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| other or tied, high volatility, leader, unblocked, same rival, opposite rival | 1,035 | 102 | 94.49 / 93.43 | 95.95 / 95.05 | 1.48 / 1.09 | 48.03 / 41.57 |
| other or tied, high volatility, leader, unblocked, same rival | 1,075 | 106 | 94.33 / 93.49 | 95.80 / 95.04 | 1.46 / 1.09 | 48.04 / 41.76 |
| large, other or tied, high volatility, leader, unblocked, same rival | 1,070 | 103 | 94.30 / 93.46 | 95.78 / 95.02 | 1.44 / 1.07 | 47.90 / 41.70 |
| large, other or tied, leader, unblocked, same rival, opposite rival | 1,644 | 165 | 93.61 / 93.43 | 95.38 / 95.15 | 1.28 / 1.03 | 45.89 / 45.16 |
| other or tied, leader, unblocked, same rival, opposite rival | 1,655 | 169 | 93.60 / 93.41 | 95.38 / 95.14 | 1.29 / 1.05 | 45.77 / 45.07 |

### Reach leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| interrupted, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 734 | 67 | 94.55 / 92.78 | 95.90 / 94.73 | 1.36 / 1.19 (small sample) | 46.21 / 44.92 (small sample) |
| large, interrupted, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 729 | 64 | 94.51 / 92.73 | 95.87 / 94.69 | 1.33 / 1.15 (small sample) | 45.90 / 44.97 (small sample) |
| other or tied, high volatility, leader, unblocked, same rival, opposite rival | 1,035 | 102 | 94.49 / 93.43 | 95.95 / 95.05 | 1.48 / 1.09 | 48.03 / 41.57 |

### Largest excess in reach

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, dense, interrupted, own deeper, low volatility, leader, opposite rival | 537 | 107 | 81.01 / 74.30 | 87.44 / 83.41 | 0.94 / 1.12 | 48.11 / 52.30 |
| near, interrupted, own deeper, low volatility, leader, no same rival | 783 | 157 | 82.63 / 75.99 | 88.35 / 84.65 | 0.98 / 1.12 | 46.69 / 51.80 |
| interrupted, own deeper, low volatility, leader, unblocked, no same rival | 814 | 159 | 80.22 / 73.59 | 86.86 / 82.84 | 0.97 / 1.15 | 46.34 / 51.87 |

### Progress leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| other or tied, high volatility, leader, unblocked, same rival, opposite rival | 1,035 | 102 | 94.49 / 93.43 | 95.95 / 95.05 | 1.48 / 1.09 | 48.03 / 41.57 |
| large, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 1,030 | 99 | 94.47 / 93.40 | 95.93 / 95.02 | 1.46 / 1.07 (small sample) | 47.88 / 41.50 (small sample) |
| interrupted, other or tied, high volatility, leader, unblocked, same rival, opposite rival | 734 | 67 | 94.55 / 92.78 | 95.90 / 94.73 | 1.36 / 1.19 (small sample) | 46.21 / 44.92 (small sample) |

### Largest excess in progress

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| far, low density, unblocked | 527 | 96 | 34.16 / 29.79 | 59.59 / 54.52 | 2.69 / 2.56 (small sample) | 49.65 / 51.86 (small sample) |
| far, low density, own deeper, low volatility, no same rival, opposite rival | 500 | 27 | 10.00 / 8.00 | 37.07 / 32.21 | 1.92 / 3.09 (small sample) | 51.45 / 60.04 (small sample) |
| dense, interrupted, own deeper, low volatility, leader, unblocked, opposite rival | 502 | 88 | 81.08 / 74.70 | 87.45 / 82.70 | 0.82 / 1.00 (small sample) | 46.05 / 52.00 (small sample) |

### Speed leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| small, dense, high volatility, nonleader, intervening, no same rival | 1,850 | 115 | 11.30 / 10.92 | 39.57 / 38.59 | 7.62 / 7.29 | 55.63 / 57.38 |
| small, dense, high volatility, intervening, no same rival | 1,890 | 117 | 11.22 / 10.85 | 39.49 / 38.51 | 7.52 / 7.23 | 55.12 / 56.96 |
| dense, high volatility, intervening, no same rival, opposite rival | 1,935 | 102 | 9.61 / 9.41 | 37.74 / 37.07 | 7.45 / 6.12 | 55.24 / 55.74 |

### Largest excess in speed

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| dense, high volatility, intervening, no same rival, opposite rival | 1,935 | 102 | 9.61 / 9.41 | 37.74 / 37.07 | 7.45 / 6.12 | 55.24 / 55.74 |
| dense, intervening, no same rival, opposite rival | 2,442 | 110 | 8.27 / 8.15 | 35.69 / 34.98 | 7.04 / 5.80 | 55.62 / 55.35 |
| far, small, dense, other or tied, high volatility, no same rival, opposite rival | 645 | 122 | 28.22 / 27.75 | 53.53 / 52.50 | 5.10 / 3.91 | 50.28 / 50.29 |

### Efficiency leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| far, large, interrupted, high volatility, leader, same rival, opposite rival | 1,270 | 143 | 15.98 / 19.84 | 42.29 / 47.42 | 4.05 / 4.26 | 62.14 / 59.58 |
| far, large, dense, interrupted, high volatility, leader | 1,186 | 105 | 14.00 / 15.51 | 39.82 / 44.48 | 4.77 / 4.96 | 61.83 / 60.38 |
| far, interrupted, high volatility, leader, same rival, opposite rival | 1,325 | 149 | 16.08 / 20.23 | 42.72 / 47.67 | 3.97 / 4.14 | 61.60 / 58.43 |

### Largest excess in efficiency

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| large, other or tied, unblocked, no opposite rival | 555 | 115 | 86.85 / 87.21 | 91.26 / 91.94 | 1.44 / 1.11 | 51.08 / 38.44 |
| near, large, other or tied, unblocked, no opposite rival | 534 | 112 | 88.01 / 88.76 | 91.87 / 92.65 | 1.37 / 1.08 | 51.37 / 38.94 |
| small, persistent, other or tied, high volatility, no same rival, opposite rival | 528 | 124 | 39.39 / 42.61 | 61.78 / 62.72 | 2.58 / 2.01 | 54.94 / 44.64 |

## 60 minutes

1,444 of 23,922 eligible groups have positive gaps on all four measures.

### Nearby leaders on the deeper side

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, own deeper, leader | 5,598 | 1,582 | 82.76 / 83.24 | 89.50 / 89.54 | 1.25 / 1.36 | 40.42 / 43.07 |

### Highest reach among groups with four positive gaps

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| large, other or tied, leader, unblocked, same rival | 1,210 | 137 | 96.20 / 96.12 | 97.38 / 97.14 | 1.15 / 0.99 | 41.81 / 40.78 |
| other or tied, leader, unblocked, same rival | 1,218 | 139 | 96.14 / 96.06 | 97.35 / 97.10 | 1.17 / 0.99 | 42.18 / 40.62 |
| near, large, persistent, other or tied, high volatility, leader, unblocked | 552 | 134 | 94.02 / 92.21 | 95.84 / 95.11 | 1.27 / 1.09 | 44.14 / 40.31 |
| near, large, persistent, other or tied, high volatility, leader, unblocked, opposite rival | 528 | 131 | 93.94 / 91.86 | 95.77 / 94.89 | 1.26 / 1.09 | 43.39 / 40.23 |
| near, persistent, other or tied, high volatility, leader, unblocked | 554 | 135 | 93.86 / 92.24 | 95.84 / 95.13 | 1.26 / 1.09 | 43.92 / 40.10 |

### Reach leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| other or tied, high volatility, leader, unblocked, same rival | 764 | 80 | 96.60 / 95.94 | 97.63 / 97.05 | 1.45 / 1.09 (small sample) | 43.15 / 39.50 (small sample) |
| large, other or tied, high volatility, leader, unblocked, same rival | 761 | 78 | 96.58 / 95.93 | 97.62 / 97.04 | 1.42 / 1.08 (small sample) | 42.53 / 39.74 (small sample) |
| other or tied, high volatility, leader, unblocked, same rival, opposite rival | 737 | 77 | 96.47 / 95.93 | 97.54 / 97.08 | 1.47 / 1.08 (small sample) | 42.60 / 38.79 (small sample) |

### Largest excess in reach

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, large, low density, persistent, own deeper, low volatility, nonleader, intervening, opposite rival | 563 | 232 | 58.08 / 52.04 | 74.34 / 74.48 | 1.06 / 1.11 | 35.31 / 35.36 |
| near, large, low density, persistent, own deeper, low volatility, nonleader, intervening | 564 | 232 | 57.98 / 51.95 | 74.36 / 74.47 | 1.06 / 1.11 | 35.31 / 35.36 |
| near, low density, persistent, own deeper, low volatility, nonleader, intervening | 693 | 273 | 55.27 / 49.35 | 72.48 / 72.39 | 1.06 / 1.15 | 35.17 / 35.70 |

### Progress leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| other or tied, high volatility, leader, unblocked, same rival | 764 | 80 | 96.60 / 95.94 | 97.63 / 97.05 | 1.45 / 1.09 (small sample) | 43.15 / 39.50 (small sample) |
| large, other or tied, high volatility, leader, unblocked, same rival | 761 | 78 | 96.58 / 95.93 | 97.62 / 97.04 | 1.42 / 1.08 (small sample) | 42.53 / 39.74 (small sample) |
| large, dense, other or tied, leader, unblocked, same rival | 703 | 82 | 96.44 / 96.30 | 97.55 / 97.39 | 1.18 / 0.93 (small sample) | 42.51 / 39.33 (small sample) |

### Largest excess in progress

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| interrupted, other or tied, high volatility, no same rival, no opposite rival | 561 | 155 | 60.96 / 58.82 | 79.68 / 75.92 | 3.13 / 3.22 | 39.08 / 35.52 |
| far, low density, interrupted, own deeper, high volatility, no same rival | 526 | 86 | 25.67 / 22.81 | 51.49 / 48.15 | 2.79 / 2.86 (small sample) | 43.64 / 45.41 (small sample) |
| far, low density, interrupted, high volatility, no same rival | 794 | 154 | 28.09 / 25.94 | 54.74 / 51.53 | 2.70 / 2.73 | 41.25 / 43.26 |

### Speed leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| dense, other or tied, high volatility, nonleader, intervening, no same rival | 641 | 116 | 26.52 / 25.59 | 57.12 / 56.63 | 6.86 / 6.08 | 44.69 / 42.56 |
| dense, other or tied, high volatility, intervening, no same rival | 700 | 120 | 25.86 / 24.43 | 55.92 / 55.07 | 6.69 / 5.92 | 44.02 / 41.69 |
| dense, other or tied, nonleader, intervening, no same rival | 689 | 121 | 25.40 / 24.67 | 55.70 / 55.56 | 6.61 / 5.89 | 44.09 / 42.59 |

### Largest excess in speed

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| other or tied, high volatility, nonleader, intervening, no same rival, opposite rival | 572 | 103 | 25.00 / 23.95 | 55.41 / 55.88 | 6.18 / 4.88 | 45.54 / 44.87 |
| other or tied, high volatility, intervening, no same rival, opposite rival | 602 | 105 | 24.42 / 23.42 | 54.74 / 54.92 | 6.10 / 4.81 | 45.24 / 44.35 |
| other or tied, intervening, no same rival, opposite rival | 786 | 120 | 21.25 / 20.87 | 51.64 / 52.58 | 5.53 / 4.40 | 45.15 / 45.01 |

### Efficiency leaders

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| near, large, unblocked, no opposite rival | 509 | 123 | 91.94 / 90.96 | 94.72 / 94.35 | 1.36 / 1.09 | 49.77 / 35.90 |
| large, dense, interrupted, own deeper, high volatility, leader, intervening | 739 | 131 | 21.92 / 26.66 | 48.90 / 54.08 | 3.41 / 3.49 | 49.69 / 50.78 |
| large, dense, interrupted, own deeper, high volatility, leader, intervening, opposite rival | 699 | 127 | 22.32 / 27.32 | 49.26 / 54.38 | 3.33 / 3.38 | 49.55 / 50.36 |

### Largest excess in efficiency

| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| large, unblocked, no opposite rival | 538 | 136 | 91.08 / 89.22 | 94.17 / 93.69 | 1.62 / 1.20 | 48.38 / 34.38 |
| near, large, unblocked, no opposite rival | 509 | 123 | 91.94 / 90.96 | 94.72 / 94.35 | 1.36 / 1.09 | 49.77 / 35.90 |
| near, other or tied, unblocked, no opposite rival | 610 | 172 | 91.64 / 92.13 | 94.73 / 95.33 | 1.38 / 1.21 | 47.25 / 37.24 |
