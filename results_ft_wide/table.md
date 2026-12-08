| Method | False switches / min | Missed | Miss rate | Event F1 | Median latency (s) | p90 latency (s) | Frame acc. |
|---|---|---|---|---|---|---|---|
| Raw argmax | 81.90 [67.57, 98.89] | 16/130 | 0.12 | 0.22 | 0.04 | 0.33 | 0.81 |
| EMA + hysteresis | 4.95 [2.67, 7.56] | 47/130 | 0.36 | 0.64 | 0.29 | 0.65 | 0.81 |
| FlowReturn (motion only) | 9.89 [6.27, 14.26] | 88/130 | 0.68 | 0.32 | 0.04 | 0.54 | 0.62 |
| FlowGated (ours) | 5.16 [2.31, 8.74] | 45/130 | 0.35 | 0.64 | 0.29 | 0.65 | 0.81 |
