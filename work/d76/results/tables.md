# D76 generated tables (anchor-fit cost unless noted)

Anchor-fit: phi=2.75 t_row=0.010766580534022394; pred={'n2': 22.69, 'n4': 13.76, 'n8': 8.64} obs={'n2': 22.16, 'n4': 13.89, 'n8': 8.64}

## Main 8-stream scenarios (seed avg 0,1,2, anchor_fit)

### prose8
| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| uniform1 | 68.3 | 8.36 | 16.0 | 0.86 | 74 | 0 | 0 |
| uniform3 | 49.8 | 5.89 | 32.0 | 0.58 | 41 | 0 | 0 |
| uniform4 | 41.6 | 4.85 | 40.0 | 0.47 | 35 | 0 | 0 |
| uniform6 | 30.7 | 3.53 | 56.0 | 0.34 | 22 | 0 | 0 |
| uniform8 | 23.9 | 2.69 | 72.0 | 0.27 | 17 | 0 | 0 |
| ref | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| ref_tuned | 50.0 | 5.74 | 28.8 | 0.57 | 35 | 1 | 0 |
| ref_nonadaptive | 23.9 | 2.69 | 72.0 | 0.27 | 17 | 0 | 0 |
| sched_adapt8 | 53.1 | 3.77 | 22.0 | 0.64 | 35 | 0 | 0 |
| fair | 69.1 | 8.24 | 9.3 | 0.96 | 56 | 1 | 0 |
| fair_chain | 69.1 | 8.24 | 9.3 | 0.96 | 56 | 1 | 0 |
| fair_agg | 69.1 | 7.92 | 9.7 | 0.95 | 55 | 1 | 0 |
| fair_oracle | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |

### code8
| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| uniform1 | 73.5 | 9.00 | 16.0 | 0.92 | 83 | 0 | 0 |
| uniform3 | 56.4 | 6.73 | 32.0 | 0.65 | 56 | 0 | 0 |
| uniform4 | 46.1 | 5.51 | 40.0 | 0.53 | 41 | 0 | 0 |
| uniform6 | 33.7 | 3.98 | 56.0 | 0.38 | 27 | 0 | 0 |
| uniform8 | 26.3 | 2.99 | 72.0 | 0.29 | 21 | 0 | 0 |
| ref | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| ref_tuned | 43.0 | 4.97 | 42.2 | 0.49 | 36 | 1 | 0 |
| ref_nonadaptive | 26.3 | 2.99 | 72.0 | 0.29 | 21 | 0 | 0 |
| sched_adapt8 | 53.7 | 3.99 | 31.0 | 0.63 | 27 | 2 | 0 |
| fair | 72.0 | 8.81 | 13.0 | 0.94 | 82 | 0 | 0 |
| fair_chain | 72.0 | 8.81 | 13.0 | 0.94 | 82 | 0 | 0 |
| fair_agg | 73.2 | 6.06 | 15.2 | 0.93 | 52 | 1 | 0 |
| fair_oracle | 73.5 | 9.00 | 16.0 | 0.92 | 83 | 0 | 0 |

### edit8
| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| uniform1 | 75.5 | 9.30 | 16.0 | 0.95 | 87 | 0 | 0 |
| uniform3 | 77.9 | 9.45 | 32.0 | 0.91 | 76 | 0 | 0 |
| uniform4 | 78.2 | 9.39 | 40.0 | 0.90 | 69 | 0 | 0 |
| uniform6 | 78.9 | 9.24 | 56.0 | 0.89 | 53 | 0 | 0 |
| uniform8 | 78.8 | 9.25 | 72.0 | 0.88 | 63 | 0 | 0 |
| ref | 92.4 | 10.35 | 105.8 | 1.00 | 60 | 0 | 0 |
| ref_tuned | 85.3 | 9.86 | 115.8 | 0.93 | 52 | 0 | 0 |
| ref_nonadaptive | 85.2 | 9.86 | 115.9 | 0.93 | 52 | 4 | 0 |
| sched_adapt8 | 79.0 | 6.51 | 56.2 | 0.89 | 18 | 6 | 0 |
| fair | 72.8 | 9.00 | 12.0 | 0.97 | 80 | 1 | 0 |
| fair_chain | 86.2 | 10.72 | 40.4 | 0.98 | 88 | 1 | 0 |
| fair_agg | 79.1 | 8.28 | 18.2 | 0.97 | 73 | 1 | 0 |
| fair_oracle | 88.0 | 10.99 | 39.5 | 1.00 | 92 | 0 | 0 |

### json8
| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| uniform1 | 79.4 | 9.93 | 16.0 | 1.00 | 98 | 0 | 0 |
| uniform3 | 86.0 | 10.75 | 32.0 | 1.00 | 104 | 0 | 0 |
| uniform4 | 87.5 | 10.94 | 40.0 | 1.00 | 105 | 0 | 0 |
| uniform6 | 70.1 | 8.49 | 55.1 | 0.80 | 71 | 3 | 0 |
| uniform8 | 65.2 | 7.62 | 67.3 | 0.73 | 57 | 1 | 0 |
| ref | 87.9 | 9.72 | 46.7 | 1.00 | 58 | 0 | 0 |
| ref_tuned | 65.4 | 7.57 | 69.6 | 0.74 | 51 | 2 | 0 |
| ref_nonadaptive | 65.4 | 7.56 | 69.6 | 0.74 | 53 | 4 | 0 |
| sched_adapt8 | 70.8 | 8.43 | 54.7 | 0.80 | 71 | 0 | 0 |
| fair | 79.5 | 9.94 | 16.1 | 1.00 | 98 | 0 | 0 |
| fair_chain | 86.7 | 10.81 | 37.4 | 1.00 | 99 | 1 | 0 |
| fair_agg | 79.5 | 9.94 | 16.1 | 1.00 | 98 | 0 | 0 |
| fair_oracle | 76.2 | 9.52 | 14.3 | 1.00 | 81 | 0 | 0 |

### math8
| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| uniform1 | 63.4 | 7.74 | 16.0 | 0.80 | 68 | 0 | 0 |
| uniform3 | 44.5 | 5.06 | 32.0 | 0.52 | 35 | 0 | 0 |
| uniform4 | 37.5 | 4.41 | 40.0 | 0.43 | 29 | 0 | 0 |
| uniform6 | 27.6 | 3.03 | 56.0 | 0.31 | 21 | 0 | 0 |
| uniform8 | 21.7 | 2.43 | 72.0 | 0.24 | 15 | 0 | 0 |
| ref | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| ref_tuned | 56.6 | 6.37 | 19.3 | 0.67 | 43 | 1 | 0 |
| ref_nonadaptive | 21.7 | 2.43 | 72.0 | 0.24 | 15 | 0 | 0 |
| sched_adapt8 | 52.9 | 4.48 | 18.7 | 0.66 | 36 | 1 | 0 |
| fair | 69.2 | 8.64 | 8.5 | 0.97 | 84 | 0 | 0 |
| fair_chain | 69.2 | 8.64 | 8.5 | 0.97 | 84 | 0 | 0 |
| fair_agg | 69.2 | 8.64 | 8.5 | 0.97 | 84 | 0 | 0 |
| fair_oracle | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |

### mixed8
| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| uniform1 | 65.6 | 6.36 | 16.0 | 0.83 | 55 | 0 | 0 |
| uniform3 | 52.6 | 3.52 | 32.0 | 0.61 | 28 | 0 | 0 |
| uniform4 | 47.7 | 2.94 | 40.0 | 0.55 | 22 | 0 | 0 |
| uniform6 | 39.6 | 2.14 | 55.9 | 0.44 | 16 | 0 | 0 |
| uniform8 | 35.0 | 1.72 | 71.4 | 0.39 | 13 | 0 | 0 |
| ref | 84.9 | 2.95 | 29.2 | 1.00 | 26 | 0 | 0 |
| ref_tuned | 63.9 | 2.25 | 43.7 | 0.72 | 17 | 4 | 0 |
| ref_nonadaptive | 39.7 | 1.59 | 78.6 | 0.44 | 12 | 0 | 0 |
| sched_adapt8 | 61.7 | 3.08 | 27.7 | 0.73 | 28 | 2 | 0 |
| fair | 69.2 | 8.53 | 8.8 | 0.98 | 79 | 0 | 0 |
| fair_chain | 69.1 | 8.59 | 8.5 | 0.98 | 82 | 0 | 0 |
| fair_agg | 77.6 | 5.33 | 14.8 | 0.97 | 48 | 2 | 0 |
| fair_oracle | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |

### pe4_4
| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| uniform1 | 72.4 | 8.43 | 16.0 | 0.91 | 75 | 0 | 0 |
| uniform3 | 64.2 | 5.95 | 32.0 | 0.74 | 42 | 0 | 0 |
| uniform4 | 60.1 | 4.86 | 40.0 | 0.69 | 34 | 0 | 0 |
| uniform6 | 55.4 | 3.60 | 56.0 | 0.62 | 20 | 0 | 0 |
| uniform8 | 52.3 | 2.89 | 72.0 | 0.58 | 15 | 0 | 0 |
| ref | 89.4 | 1.59 | 56.7 | 1.00 | 14 | 4 | 0 |
| ref_tuned | 76.3 | 2.35 | 72.2 | 0.84 | 13 | 0 | 0 |
| ref_nonadaptive | 61.4 | 2.26 | 94.2 | 0.68 | 11 | 0 | 0 |
| sched_adapt8 | 68.5 | 2.38 | 37.0 | 0.80 | 19 | 2 | 0 |
| fair | 68.6 | 8.39 | 9.1 | 0.97 | 71 | 0 | 0 |
| fair_chain | 68.7 | 8.41 | 8.8 | 0.97 | 71 | 1 | 0 |
| fair_agg | 78.9 | 4.77 | 16.8 | 0.97 | 43 | 0 | 0 |
| fair_oracle | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |

### accept8
| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |
| uniform1 | 70.1 | 7.76 | 16.0 | 0.88 | 67 | 0 | 0 |
| uniform3 | 57.1 | 5.36 | 32.0 | 0.66 | 38 | 0 | 0 |
| uniform4 | 50.1 | 4.48 | 40.0 | 0.58 | 33 | 0 | 0 |
| uniform6 | 42.1 | 3.31 | 56.0 | 0.47 | 20 | 0 | 0 |
| uniform8 | 37.0 | 2.62 | 72.0 | 0.41 | 15 | 0 | 0 |
| ref | 85.8 | 2.66 | 32.5 | 1.00 | 23 | 1 | 0 |
| ref_tuned | 68.8 | 2.67 | 51.9 | 0.76 | 19 | 5 | 0 |
| ref_nonadaptive | 43.9 | 2.27 | 82.5 | 0.49 | 14 | 4 | 0 |
| sched_adapt8 | 62.3 | 3.06 | 36.8 | 0.72 | 23 | 1 | 0 |
| fair | 68.9 | 8.54 | 8.8 | 0.97 | 80 | 1 | 0 |
| fair_chain | 68.9 | 8.55 | 8.6 | 0.97 | 81 | 0 | 0 |
| fair_agg | 77.2 | 5.23 | 15.2 | 0.97 | 48 | 3 | 0 |
| fair_oracle | 69.2 | 8.65 | 8.0 | 1.00 | 86 | 0 | 0 |

## Stream-count scaling (single seed 0, 40s horizon, anchor_fit)
| stream | policy | agg | worst | rows/step | tok/row | minwin |
|---|---|---:|---:|---:|---:|---:|
| prose1 | none | 24.8 | 24.77 | 1.0 | 1.00 | 247 |
| prose1 | uniform1 | 34.1 | 34.08 | 2.0 | 0.86 | 324 |
| prose1 | uniform3 | 31.8 | 31.77 | 4.0 | 0.57 | 299 |
| prose1 | uniform8 | 19.8 | 19.81 | 9.0 | 0.27 | 169 |
| prose1 | ref | 19.8 | 19.81 | 9.0 | 0.27 | 169 |
| prose1 | sched_adapt8 | 24.8 | 24.79 | 1.0 | 1.00 | 247 |
| prose1 | fair | 34.1 | 34.06 | 2.0 | 0.86 | 324 |
| prose1 | fair_chain | 34.1 | 34.06 | 2.0 | 0.86 | 324 |
| prose1 | fair_oracle | 34.7 | 34.72 | 3.0 | 0.71 | 333 |
| prose2 | none | 39.1 | 19.57 | 2.0 | 1.00 | 195 |
| prose2 | uniform1 | 47.3 | 23.56 | 4.0 | 0.86 | 227 |
| prose2 | uniform3 | 39.4 | 19.57 | 8.0 | 0.57 | 188 |
| prose2 | uniform8 | 22.4 | 11.02 | 18.0 | 0.27 | 86 |
| prose2 | ref | 45.5 | 21.78 | 5.3 | 0.74 | 207 |
| prose2 | sched_adapt8 | 39.1 | 19.57 | 2.0 | 1.00 | 195 |
| prose2 | fair | 47.3 | 23.55 | 4.0 | 0.86 | 227 |
| prose2 | fair_chain | 47.3 | 23.55 | 4.0 | 0.86 | 227 |
| prose2 | fair_oracle | 47.3 | 23.56 | 4.0 | 0.86 | 227 |
| prose4 | none | 55.0 | 13.76 | 4.0 | 1.00 | 137 |
| prose4 | uniform1 | 59.4 | 14.73 | 8.0 | 0.86 | 140 |
| prose4 | uniform3 | 45.5 | 11.16 | 16.0 | 0.57 | 99 |
| prose4 | uniform8 | 24.0 | 5.71 | 36.0 | 0.27 | 40 |
| prose4 | ref | 55.0 | 13.76 | 4.0 | 1.00 | 137 |
| prose4 | sched_adapt8 | 48.6 | 7.31 | 9.9 | 0.66 | 72 |
| prose4 | fair | 59.6 | 14.79 | 7.9 | 0.86 | 140 |
| prose4 | fair_chain | 59.6 | 14.79 | 7.9 | 0.86 | 140 |
| prose4 | fair_oracle | 59.4 | 14.73 | 8.0 | 0.86 | 140 |
| prose8 | none | 69.2 | 8.64 | 8.0 | 1.00 | 86 |
| prose8 | uniform1 | 68.4 | 8.27 | 16.0 | 0.86 | 74 |
| prose8 | uniform3 | 49.0 | 5.90 | 32.0 | 0.57 | 47 |
| prose8 | uniform8 | 25.5 | 2.85 | 72.0 | 0.27 | 17 |
| prose8 | ref | 69.2 | 8.64 | 8.0 | 1.00 | 86 |
| prose8 | sched_adapt8 | 52.3 | 3.61 | 22.9 | 0.63 | 35 |
| prose8 | fair | 69.3 | 8.23 | 9.5 | 0.96 | 72 |
| prose8 | fair_chain | 69.3 | 8.23 | 9.5 | 0.96 | 72 |
| prose8 | fair_oracle | 69.2 | 8.64 | 8.0 | 1.00 | 86 |
| edit1 | none | 24.8 | 24.77 | 1.0 | 1.00 | 247 |
| edit1 | uniform1 | 37.1 | 37.14 | 2.0 | 0.95 | 362 |
| edit1 | uniform3 | 48.9 | 48.90 | 4.0 | 0.90 | 470 |
| edit1 | uniform8 | 61.9 | 61.93 | 9.0 | 0.88 | 598 |
| edit1 | ref | 72.5 | 72.45 | 14.6 | 0.93 | 670 |
| edit1 | sched_adapt8 | 59.9 | 59.91 | 7.8 | 0.89 | 567 |
| edit1 | fair | 70.3 | 70.34 | 8.0 | 0.99 | 681 |
| edit1 | fair_chain | 77.2 | 77.16 | 13.8 | 0.99 | 745 |
| edit1 | fair_oracle | 77.2 | 77.25 | 13.8 | 0.99 | 748 |
| edit2 | none | 39.1 | 19.57 | 2.0 | 1.00 | 195 |
| edit2 | uniform1 | 52.0 | 25.96 | 4.0 | 0.95 | 256 |
| edit2 | uniform3 | 61.5 | 30.42 | 8.0 | 0.90 | 284 |
| edit2 | uniform8 | 70.3 | 34.74 | 18.0 | 0.88 | 320 |
| edit2 | ref | 83.1 | 41.03 | 27.5 | 0.99 | 382 |
| edit2 | sched_adapt8 | 68.6 | 32.59 | 15.6 | 0.88 | 295 |
| edit2 | fair | 76.1 | 38.07 | 11.8 | 0.98 | 347 |
| edit2 | fair_chain | 81.5 | 40.72 | 21.8 | 0.99 | 385 |
| edit2 | fair_oracle | 82.7 | 41.35 | 22.3 | 1.00 | 393 |
| edit4 | none | 55.0 | 13.76 | 4.0 | 1.00 | 137 |
| edit4 | uniform1 | 66.0 | 16.45 | 8.0 | 0.95 | 160 |
| edit4 | uniform3 | 70.8 | 17.41 | 16.0 | 0.89 | 154 |
| edit4 | uniform8 | 75.4 | 18.38 | 36.0 | 0.88 | 153 |
| edit4 | ref | 88.6 | 20.39 | 54.5 | 1.00 | 169 |
| edit4 | sched_adapt8 | 73.9 | 17.09 | 30.3 | 0.88 | 149 |
| edit4 | fair | 78.8 | 19.22 | 15.7 | 0.98 | 155 |
| edit4 | fair_chain | 83.7 | 20.81 | 30.0 | 0.99 | 193 |
| edit4 | fair_oracle | 85.6 | 21.40 | 31.3 | 1.00 | 199 |
| edit8 | none | 69.2 | 8.64 | 8.0 | 1.00 | 86 |
| edit8 | uniform1 | 75.2 | 9.29 | 16.0 | 0.95 | 87 |
| edit8 | uniform3 | 77.1 | 8.96 | 32.0 | 0.90 | 78 |
| edit8 | uniform8 | 80.0 | 9.03 | 72.0 | 0.88 | 70 |
| edit8 | ref | 91.3 | 10.35 | 108.8 | 1.00 | 64 |
| edit8 | sched_adapt8 | 78.1 | 8.75 | 61.1 | 0.88 | 65 |
| edit8 | fair | 71.4 | 8.76 | 12.2 | 0.96 | 80 |
| edit8 | fair_chain | 85.2 | 10.58 | 38.2 | 0.98 | 88 |
| edit8 | fair_oracle | 86.1 | 10.76 | 36.0 | 1.00 | 95 |

## Cost assumption sensitivity (seed 0)
| scenario | cost | policy | agg | worst | rows | tok/row |
|---|---|---|---:|---:|---:|---:|
| prose8 | b02 | none | 74.4 | 9.30 | 8.0 | 1.00 |
| prose8 | b02 | uniform1 | 80.4 | 9.85 | 16.0 | 0.86 |
| prose8 | b02 | uniform3 | 61.1 | 7.09 | 32.0 | 0.57 |
| prose8 | b02 | uniform8 | 31.1 | 3.51 | 72.0 | 0.27 |
| prose8 | b02 | ref | 74.4 | 9.30 | 8.0 | 1.00 |
| prose8 | b02 | ref_tuned | 62.5 | 7.36 | 28.2 | 0.58 |
| prose8 | b02 | fair | 80.1 | 9.80 | 15.3 | 0.87 |
| prose8 | b02 | fair_chain | 80.1 | 9.80 | 15.3 | 0.87 |
| prose8 | b02 | fair_oracle | 80.4 | 9.85 | 16.0 | 0.86 |
| code8 | b02 | none | 74.4 | 9.30 | 8.0 | 1.00 |
| code8 | b02 | uniform1 | 86.3 | 10.61 | 16.0 | 0.92 |
| code8 | b02 | uniform3 | 70.1 | 8.47 | 32.0 | 0.65 |
| code8 | b02 | uniform8 | 34.5 | 4.09 | 72.0 | 0.29 |
| code8 | b02 | ref | 74.4 | 9.30 | 8.0 | 1.00 |
| code8 | b02 | ref_tuned | 54.6 | 6.34 | 42.4 | 0.49 |
| code8 | b02 | fair | 86.3 | 10.62 | 16.2 | 0.92 |
| code8 | b02 | fair_chain | 86.3 | 10.62 | 16.2 | 0.92 |
| code8 | b02 | fair_oracle | 86.3 | 10.61 | 16.0 | 0.92 |
| edit8 | b02 | none | 74.4 | 9.30 | 8.0 | 1.00 |
| edit8 | b02 | uniform1 | 88.5 | 10.93 | 16.0 | 0.95 |
| edit8 | b02 | uniform3 | 96.3 | 11.89 | 32.0 | 0.90 |
| edit8 | b02 | uniform8 | 100.5 | 11.72 | 72.0 | 0.87 |
| edit8 | b02 | ref | 119.4 | 13.31 | 104.9 | 1.00 |
| edit8 | b02 | ref_tuned | 111.0 | 12.49 | 115.1 | 0.92 |
| edit8 | b02 | fair | 101.4 | 12.55 | 24.5 | 0.98 |
| edit8 | b02 | fair_chain | 107.7 | 13.44 | 37.8 | 0.98 |
| edit8 | b02 | fair_oracle | 109.4 | 13.67 | 36.8 | 1.00 |
| mixed8 | b02 | none | 74.4 | 9.30 | 8.0 | 1.00 |
| mixed8 | b02 | uniform1 | 77.4 | 7.38 | 16.0 | 0.83 |
| mixed8 | b02 | uniform3 | 65.0 | 4.44 | 32.0 | 0.61 |
| mixed8 | b02 | uniform8 | 45.6 | 2.39 | 71.4 | 0.39 |
| mixed8 | b02 | ref | 104.8 | 3.78 | 28.4 | 1.00 |
| mixed8 | b02 | ref_tuned | 81.5 | 3.05 | 42.1 | 0.72 |
| mixed8 | b02 | fair | 75.3 | 9.05 | 9.3 | 0.97 |
| mixed8 | b02 | fair_chain | 74.4 | 9.25 | 8.5 | 0.97 |
| mixed8 | b02 | fair_oracle | 74.4 | 9.30 | 8.0 | 1.00 |
| pe4_4 | b02 | none | 74.4 | 9.30 | 8.0 | 1.00 |
| pe4_4 | b02 | uniform1 | 84.7 | 9.93 | 16.0 | 0.91 |
| pe4_4 | b02 | uniform3 | 79.4 | 7.55 | 32.0 | 0.74 |
| pe4_4 | b02 | uniform8 | 66.1 | 3.71 | 72.0 | 0.57 |
| pe4_4 | b02 | ref | 114.7 | 2.03 | 57.3 | 1.00 |
| pe4_4 | b02 | ref_tuned | 98.8 | 3.18 | 71.2 | 0.84 |
| pe4_4 | b02 | fair | 83.7 | 9.12 | 13.9 | 0.94 |
| pe4_4 | b02 | fair_chain | 82.8 | 9.67 | 12.7 | 0.94 |
| pe4_4 | b02 | fair_oracle | 82.5 | 9.73 | 12.4 | 0.95 |
| prose8 | phi=0.0 | none | 100.2 | 12.53 | 8.0 | 1.00 |
| prose8 | phi=0.0 | uniform1 | 86.2 | 10.54 | 16.0 | 0.86 |
| prose8 | phi=0.0 | ref | 100.2 | 12.53 | 8.0 | 1.00 |
| prose8 | phi=0.0 | fair | 100.2 | 12.53 | 8.4 | 0.99 |
| prose8 | phi=0.0 | fair_chain | 100.2 | 12.53 | 8.4 | 0.99 |
| prose8 | phi=0.0 | fair_oracle | 100.2 | 12.53 | 8.0 | 1.00 |
| edit8 | phi=0.0 | none | 100.2 | 12.53 | 8.0 | 1.00 |
| edit8 | phi=0.0 | uniform1 | 95.0 | 11.72 | 16.0 | 0.95 |
| edit8 | phi=0.0 | ref | 103.0 | 11.70 | 108.3 | 1.00 |
| edit8 | phi=0.0 | fair | 97.5 | 12.13 | 10.5 | 0.97 |
| edit8 | phi=0.0 | fair_chain | 98.3 | 12.22 | 9.8 | 0.97 |
| edit8 | phi=0.0 | fair_oracle | 100.2 | 12.53 | 8.5 | 1.00 |
| pe4_4 | phi=0.0 | none | 100.2 | 12.53 | 8.0 | 1.00 |
| pe4_4 | phi=0.0 | uniform1 | 91.0 | 10.51 | 16.0 | 0.91 |
| pe4_4 | phi=0.0 | ref | 101.6 | 1.77 | 58.3 | 1.00 |
| pe4_4 | phi=0.0 | fair | 99.1 | 11.56 | 9.3 | 0.98 |
| pe4_4 | phi=0.0 | fair_chain | 99.2 | 12.31 | 8.4 | 0.98 |
| pe4_4 | phi=0.0 | fair_oracle | 100.2 | 12.53 | 8.0 | 1.00 |
| mixed8 | phi=0.0 | none | 100.2 | 12.53 | 8.0 | 1.00 |
| mixed8 | phi=0.0 | uniform1 | 83.1 | 7.87 | 16.0 | 0.83 |
| mixed8 | phi=0.0 | ref | 100.9 | 3.61 | 28.4 | 1.00 |
| mixed8 | phi=0.0 | fair | 99.7 | 11.85 | 9.0 | 0.98 |
| mixed8 | phi=0.0 | fair_chain | 99.7 | 12.44 | 8.3 | 0.98 |
| mixed8 | phi=0.0 | fair_oracle | 100.2 | 12.53 | 8.0 | 1.00 |
| prose8 | phi=2.75 | none | 74.5 | 9.32 | 8.0 | 1.00 |
| prose8 | phi=2.75 | uniform1 | 73.5 | 8.93 | 16.0 | 0.86 |
| prose8 | phi=2.75 | ref | 74.5 | 9.32 | 8.0 | 1.00 |
| prose8 | phi=2.75 | fair | 74.6 | 8.93 | 9.3 | 0.96 |
| prose8 | phi=2.75 | fair_chain | 74.6 | 8.93 | 9.3 | 0.96 |
| prose8 | phi=2.75 | fair_oracle | 74.5 | 9.32 | 8.0 | 1.00 |
| edit8 | phi=2.75 | none | 74.5 | 9.32 | 8.0 | 1.00 |
| edit8 | phi=2.75 | uniform1 | 81.0 | 10.02 | 16.0 | 0.95 |
| edit8 | phi=2.75 | ref | 99.9 | 11.26 | 107.9 | 1.00 |
| edit8 | phi=2.75 | fair | 76.9 | 9.57 | 12.0 | 0.96 |
| edit8 | phi=2.75 | fair_chain | 89.7 | 11.15 | 36.9 | 0.98 |
| edit8 | phi=2.75 | fair_oracle | 93.5 | 11.69 | 35.4 | 1.00 |
| pe4_4 | phi=2.75 | none | 74.5 | 9.32 | 8.0 | 1.00 |
| pe4_4 | phi=2.75 | uniform1 | 77.8 | 8.96 | 16.0 | 0.91 |
| pe4_4 | phi=2.75 | ref | 96.0 | 1.67 | 58.5 | 1.00 |
| pe4_4 | phi=2.75 | fair | 73.5 | 8.90 | 9.5 | 0.96 |
| pe4_4 | phi=2.75 | fair_chain | 73.7 | 9.01 | 8.9 | 0.96 |
| pe4_4 | phi=2.75 | fair_oracle | 74.5 | 9.32 | 8.0 | 1.00 |
| mixed8 | phi=2.75 | none | 74.5 | 9.32 | 8.0 | 1.00 |
| mixed8 | phi=2.75 | uniform1 | 70.9 | 6.82 | 16.0 | 0.83 |
| mixed8 | phi=2.75 | ref | 91.6 | 3.27 | 28.6 | 1.00 |
| mixed8 | phi=2.75 | fair | 74.5 | 9.03 | 9.2 | 0.96 |
| mixed8 | phi=2.75 | fair_chain | 74.3 | 9.16 | 8.7 | 0.96 |
| mixed8 | phi=2.75 | fair_oracle | 74.5 | 9.32 | 8.0 | 1.00 |
| prose8 | phi=5.44 | none | 59.7 | 7.46 | 8.0 | 1.00 |
| prose8 | phi=5.44 | uniform1 | 64.1 | 7.76 | 16.0 | 0.86 |
| prose8 | phi=5.44 | ref | 59.7 | 7.46 | 8.0 | 1.00 |
| prose8 | phi=5.44 | fair | 63.8 | 7.60 | 14.9 | 0.87 |
| prose8 | phi=5.44 | fair_chain | 63.8 | 7.60 | 14.9 | 0.87 |
| prose8 | phi=5.44 | fair_oracle | 64.1 | 7.76 | 16.0 | 0.86 |
| edit8 | phi=5.44 | none | 59.7 | 7.46 | 8.0 | 1.00 |
| edit8 | phi=5.44 | uniform1 | 70.7 | 8.76 | 16.0 | 0.95 |
| edit8 | phi=5.44 | ref | 97.1 | 10.78 | 108.0 | 1.00 |
| edit8 | phi=5.44 | fair | 83.3 | 10.27 | 28.3 | 0.97 |
| edit8 | phi=5.44 | fair_chain | 86.3 | 10.72 | 38.2 | 0.98 |
| edit8 | phi=5.44 | fair_oracle | 86.4 | 10.80 | 35.4 | 1.00 |
| pe4_4 | phi=5.44 | none | 59.7 | 7.46 | 8.0 | 1.00 |
| pe4_4 | phi=5.44 | uniform1 | 67.8 | 7.91 | 16.0 | 0.91 |
| pe4_4 | phi=5.44 | ref | 92.9 | 1.62 | 58.2 | 1.00 |
| pe4_4 | phi=5.44 | fair | 69.7 | 6.23 | 15.7 | 0.93 |
| pe4_4 | phi=5.44 | fair_chain | 64.9 | 7.37 | 12.8 | 0.92 |
| pe4_4 | phi=5.44 | fair_oracle | 66.1 | 7.80 | 12.4 | 0.95 |
| mixed8 | phi=5.44 | none | 59.7 | 7.46 | 8.0 | 1.00 |
| mixed8 | phi=5.44 | uniform1 | 61.7 | 5.80 | 16.0 | 0.82 |
| mixed8 | phi=5.44 | ref | 84.3 | 3.02 | 28.6 | 1.00 |
| mixed8 | phi=5.44 | fair | 62.9 | 6.60 | 10.7 | 0.95 |
| mixed8 | phi=5.44 | fair_chain | 59.5 | 7.29 | 8.9 | 0.95 |
| mixed8 | phi=5.44 | fair_oracle | 59.7 | 7.46 | 8.0 | 1.00 |
| prose8 | phi=20.0 | none | 28.7 | 3.59 | 8.0 | 1.00 |
| prose8 | phi=20.0 | uniform1 | 38.7 | 4.67 | 16.0 | 0.86 |
| prose8 | phi=20.0 | ref | 28.7 | 3.59 | 8.0 | 1.00 |
| prose8 | phi=20.0 | fair | 39.1 | 4.65 | 17.4 | 0.83 |
| prose8 | phi=20.0 | fair_chain | 39.1 | 4.65 | 17.4 | 0.83 |
| prose8 | phi=20.0 | fair_oracle | 39.5 | 4.59 | 24.0 | 0.72 |
| edit8 | phi=20.0 | none | 28.7 | 3.59 | 8.0 | 1.00 |
| edit8 | phi=20.0 | uniform1 | 41.9 | 5.14 | 16.0 | 0.95 |
| edit8 | phi=20.0 | ref | 86.8 | 9.41 | 108.2 | 1.00 |
| edit8 | phi=20.0 | fair | 67.3 | 7.09 | 36.0 | 0.97 |
| edit8 | phi=20.0 | fair_chain | 60.8 | 7.45 | 34.4 | 0.96 |
| edit8 | phi=20.0 | fair_oracle | 64.5 | 7.94 | 42.1 | 0.98 |
| pe4_4 | phi=20.0 | none | 28.7 | 3.59 | 8.0 | 1.00 |
| pe4_4 | phi=20.0 | uniform1 | 40.4 | 4.73 | 16.0 | 0.91 |
| pe4_4 | phi=20.0 | ref | 75.5 | 1.30 | 58.8 | 1.00 |
| pe4_4 | phi=20.0 | fair | 58.7 | 2.86 | 29.6 | 0.92 |
| pe4_4 | phi=20.0 | fair_chain | 38.4 | 4.43 | 16.1 | 0.86 |
| pe4_4 | phi=20.0 | fair_oracle | 39.9 | 4.76 | 18.5 | 0.83 |
| mixed8 | phi=20.0 | none | 28.7 | 3.59 | 8.0 | 1.00 |
| mixed8 | phi=20.0 | uniform1 | 36.8 | 3.50 | 16.0 | 0.83 |
| mixed8 | phi=20.0 | ref | 59.9 | 2.06 | 29.5 | 1.00 |
| mixed8 | phi=20.0 | fair | 44.4 | 2.78 | 20.4 | 0.85 |
| mixed8 | phi=20.0 | fair_chain | 30.0 | 3.48 | 11.6 | 0.83 |
| mixed8 | phi=20.0 | fair_oracle | 31.4 | 3.53 | 10.8 | 0.90 |

## transient_finish (anchor_fit)

### mixed8_finite
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| fair | 63.9 | 0.00 | 8.5 | 0.90 | 0 |
| fair_chain | 64.2 | 0.00 | 7.7 | 0.91 | 0 |
| fair_oracle | 64.4 | 0.00 | 6.6 | 1.00 | 0 |
| none | 64.4 | 0.00 | 6.6 | 1.00 | 0 |
| ref | 50.7 | 0.00 | 7.8 | 0.92 | 0 |
| sched_adapt8 | 52.0 | 0.00 | 8.0 | 0.83 | 0 |
| uniform3 | 41.6 | 0.00 | 16.4 | 0.55 | 0 |
| uniform8 | 24.1 | 0.00 | 36.2 | 0.30 | 0 |

## transient_drift (anchor_fit)

### mixed8_drift@20s
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| fair | 69.5 | 8.42 | 8.9 | 0.97 | 0 |
| fair_chain | 69.1 | 8.57 | 8.5 | 0.97 | 0 |
| fair_oracle | 69.2 | 8.65 | 8.0 | 1.00 | 0 |
| none | 69.2 | 8.65 | 8.0 | 1.00 | 0 |
| ref | 84.1 | 3.23 | 26.8 | 1.00 | 0 |
| sched_adapt8 | 59.1 | 3.07 | 28.1 | 0.71 | 0 |
| uniform3 | 52.4 | 4.82 | 32.0 | 0.61 | 0 |
| uniform8 | 34.5 | 2.11 | 71.4 | 0.38 | 0 |

## sampled_slab (anchor_fit)

### sampled12
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| agg_oracle | 77.5 | 6.27 | 24.0 | 0.92 | 0 |
| fair | 76.3 | 5.37 | 16.0 | 0.96 | 0 |
| fair_agg | 76.9 | 4.09 | 21.1 | 0.93 | 0 |
| fair_chain | 76.3 | 5.37 | 16.0 | 0.96 | 0 |
| fair_oracle | 77.5 | 6.27 | 24.0 | 0.92 | 0 |
| none | 75.7 | 6.31 | 12.0 | 1.00 | 0 |
| ref | 75.7 | 6.31 | 12.0 | 1.00 | 0 |
| ref_tuned | 43.9 | 3.21 | 64.1 | 0.48 | 2 |
| sched_adapt8 | 55.5 | 1.98 | 44.6 | 0.62 | 0 |
| uniform1 | 77.5 | 6.27 | 24.0 | 0.92 | 0 |
| uniform3 | 58.0 | 4.32 | 48.0 | 0.65 | 0 |
| uniform4 | 48.0 | 3.63 | 60.0 | 0.53 | 0 |
| uniform8 | 8.1 | 0.51 | 108.0 | 0.29 | 11 |

## cliff (anchor_fit)

### cliff1_x4
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| agg_oracle | 69.2 | 17.29 | 8.0 | 1.00 | 0 |
| fair | 69.3 | 17.32 | 8.0 | 0.99 | 0 |
| fair_flat | 69.3 | 17.32 | 8.0 | 0.99 | 0 |
| fair_mean | 69.3 | 17.32 | 8.0 | 0.99 | 0 |
| fair_oracle | 69.2 | 17.29 | 8.0 | 1.00 | 0 |
| none | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| ref | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| uniform1 | 69.2 | 17.29 | 8.0 | 1.00 | 0 |
| uniform4 | 32.8 | 8.21 | 20.0 | 0.40 | 0 |
| uniform8 | 19.2 | 4.80 | 36.0 | 0.22 | 0 |

### cliff2_x4
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| agg_oracle | 75.7 | 18.93 | 12.0 | 1.00 | 0 |
| fair | 75.9 | 18.97 | 11.7 | 0.99 | 0 |
| fair_flat | 75.8 | 18.94 | 11.7 | 0.99 | 0 |
| fair_mean | 75.9 | 18.97 | 11.7 | 0.99 | 0 |
| fair_oracle | 75.7 | 18.93 | 12.0 | 1.00 | 0 |
| none | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| ref | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| uniform1 | 69.2 | 17.29 | 8.0 | 1.00 | 0 |
| uniform4 | 49.2 | 12.31 | 20.0 | 0.60 | 0 |
| uniform8 | 28.8 | 7.21 | 36.0 | 0.33 | 0 |

### cliff4_x4
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| agg_oracle | 82.1 | 20.52 | 20.0 | 1.00 | 0 |
| fair | 78.8 | 19.69 | 14.1 | 1.00 | 0 |
| fair_flat | 75.7 | 18.92 | 11.8 | 1.00 | 0 |
| fair_mean | 79.6 | 19.89 | 14.6 | 1.00 | 0 |
| fair_oracle | 82.1 | 20.52 | 20.0 | 1.00 | 0 |
| none | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| ref | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| uniform1 | 69.2 | 17.29 | 8.0 | 1.00 | 0 |
| uniform4 | 82.1 | 20.52 | 20.0 | 1.00 | 0 |
| uniform8 | 48.0 | 12.01 | 36.0 | 0.56 | 0 |

### cliff8_x4
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| agg_oracle | 86.5 | 21.62 | 36.0 | 1.00 | 0 |
| fair | 78.8 | 19.69 | 14.1 | 1.00 | 0 |
| fair_flat | 75.7 | 18.92 | 11.8 | 1.00 | 0 |
| fair_mean | 79.6 | 19.89 | 14.6 | 1.00 | 0 |
| fair_oracle | 86.5 | 21.62 | 36.0 | 1.00 | 0 |
| none | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| ref | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| uniform1 | 69.2 | 17.29 | 8.0 | 1.00 | 0 |
| uniform4 | 82.1 | 20.52 | 20.0 | 1.00 | 0 |
| uniform8 | 86.5 | 21.62 | 36.0 | 1.00 | 0 |

## survivor95 (anchor_fit)

### steady95_x4
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| fair | 67.6 | 16.78 | 8.2 | 0.97 | 0 |
| fair_flat | 72.0 | 17.63 | 11.3 | 0.96 | 0 |
| fair_oracle | 74.8 | 18.06 | 20.2 | 0.91 | 0 |
| none | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| ref | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| uniform1 | 67.6 | 16.76 | 8.0 | 0.98 | 0 |
| uniform4 | 74.5 | 17.87 | 20.0 | 0.91 | 0 |
| uniform8 | 71.4 | 17.16 | 36.0 | 0.83 | 0 |

## pooled (pooled=False)

### code2_weak2
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| fair | 55.1 | 13.78 | 4.2 | 0.98 | 0 |
| fair_chain | 55.1 | 13.78 | 4.2 | 0.98 | 0 |
| fair_oracle | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| none | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| ref | 55.0 | 13.76 | 4.0 | 1.00 | 0 |

## pooled (pooled=True)

### code2_weak2
| policy | agg | worst | rows | tok/row | dense |
|---|---:|---:|---:|---:|---:|
| fair | 55.1 | 13.77 | 4.1 | 0.99 | 0 |
| fair_chain | 55.1 | 13.77 | 4.1 | 0.99 | 0 |
| fair_oracle | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| none | 55.0 | 13.76 | 4.0 | 1.00 | 0 |
| ref | 55.0 | 13.76 | 4.0 | 1.00 | 0 |

## rho sweep edit8
| rho | policy | agg | worst | rows | tok/row |
|---|---|---:|---:|---:|---:|
| 0.25 | none | 69.2 | 8.64 | 8.0 | 1.00 |
| 0.25 | uniform8 | 53.3 | 5.58 | 72.0 | 0.59 |
| 0.25 | ref | 38.9 | 4.05 | 108.8 | 0.43 |
| 0.25 | fair | 71.4 | 8.76 | 12.2 | 0.96 |
| 0.25 | fair_chain | 76.0 | 9.45 | 16.1 | 0.96 |
| 0.25 | fair_oracle | 78.8 | 9.85 | 15.2 | 1.00 |
| 0.5 | none | 69.2 | 8.64 | 8.0 | 1.00 |
| 0.5 | uniform8 | 73.0 | 7.91 | 72.0 | 0.81 |
| 0.5 | ref | 65.0 | 6.88 | 108.8 | 0.72 |
| 0.5 | fair | 71.4 | 8.76 | 12.2 | 0.96 |
| 0.5 | fair_chain | 79.3 | 9.85 | 23.2 | 0.96 |
| 0.5 | fair_oracle | 83.9 | 10.49 | 22.9 | 1.00 |
| 0.75 | none | 69.2 | 8.64 | 8.0 | 1.00 |
| 0.75 | uniform8 | 80.0 | 9.03 | 72.0 | 0.88 |
| 0.75 | ref | 82.5 | 9.16 | 108.8 | 0.90 |
| 0.75 | fair | 71.4 | 8.76 | 12.2 | 0.96 |
| 0.75 | fair_chain | 83.9 | 10.44 | 31.7 | 0.97 |
| 0.75 | fair_oracle | 85.2 | 10.65 | 28.7 | 1.00 |
| 1.0 | none | 69.2 | 8.64 | 8.0 | 1.00 |
| 1.0 | uniform8 | 80.0 | 9.03 | 72.0 | 0.88 |
| 1.0 | ref | 91.3 | 10.35 | 108.8 | 1.00 |
| 1.0 | fair | 71.4 | 8.76 | 12.2 | 0.96 |
| 1.0 | fair_chain | 85.2 | 10.58 | 38.2 | 0.98 |
| 1.0 | fair_oracle | 86.1 | 10.76 | 36.0 | 1.00 |

## estimator/probe sensitivity (seed 0, 40s)
| tag | scenario | variant | policy | worst | rows |
|---|---|---|---|---:|---:|
| estimator_sens | code8 | prior=(1.0, 1.0),sigma=0.5 | fair | 9.06 | 15.9 |
| estimator_sens | code8 | prior=(1.0, 1.0),sigma=0.5 | fair_chain | 9.06 | 15.9 |
| estimator_sens | mixed8 | prior=(1.0, 1.0),sigma=0.5 | fair | 8.50 | 9.1 |
| estimator_sens | mixed8 | prior=(1.0, 1.0),sigma=0.5 | fair_chain | 8.60 | 8.6 |
| estimator_sens | pe4_4 | prior=(1.0, 1.0),sigma=0.5 | fair | 8.07 | 9.8 |
| estimator_sens | pe4_4 | prior=(1.0, 1.0),sigma=0.5 | fair_chain | 8.17 | 9.1 |
| estimator_sens | prose8 | prior=(1.0, 1.0),sigma=0.5 | fair | 8.30 | 9.4 |
| estimator_sens | prose8 | prior=(1.0, 1.0),sigma=0.5 | fair_chain | 8.30 | 9.4 |
| estimator_sens | code8 | prior=(1.0, 1.0),sigma=0.75 | fair | 8.95 | 15.4 |
| estimator_sens | code8 | prior=(1.0, 1.0),sigma=0.75 | fair_chain | 8.95 | 15.4 |
| estimator_sens | mixed8 | prior=(1.0, 1.0),sigma=0.75 | fair | 8.35 | 9.3 |
| estimator_sens | mixed8 | prior=(1.0, 1.0),sigma=0.75 | fair_chain | 8.49 | 8.8 |
| estimator_sens | pe4_4 | prior=(1.0, 1.0),sigma=0.75 | fair | 8.20 | 9.6 |
| estimator_sens | pe4_4 | prior=(1.0, 1.0),sigma=0.75 | fair_chain | 8.31 | 9.0 |
| estimator_sens | prose8 | prior=(1.0, 1.0),sigma=0.75 | fair | 8.23 | 9.5 |
| estimator_sens | prose8 | prior=(1.0, 1.0),sigma=0.75 | fair_chain | 8.23 | 9.5 |
| estimator_sens | code8 | prior=(1.0, 1.0),sigma=1.0 | fair | 8.91 | 14.7 |
| estimator_sens | code8 | prior=(1.0, 1.0),sigma=1.0 | fair_chain | 8.91 | 14.7 |
| estimator_sens | mixed8 | prior=(1.0, 1.0),sigma=1.0 | fair | 8.35 | 9.3 |
| estimator_sens | mixed8 | prior=(1.0, 1.0),sigma=1.0 | fair_chain | 8.48 | 8.8 |
| estimator_sens | pe4_4 | prior=(1.0, 1.0),sigma=1.0 | fair | 8.18 | 9.6 |
| estimator_sens | pe4_4 | prior=(1.0, 1.0),sigma=1.0 | fair_chain | 8.28 | 9.0 |
| estimator_sens | prose8 | prior=(1.0, 1.0),sigma=1.0 | fair | 8.17 | 9.5 |
| estimator_sens | prose8 | prior=(1.0, 1.0),sigma=1.0 | fair_chain | 8.17 | 9.5 |
| estimator_sens | code8 | prior=(1.0, 3.0),sigma=0.5 | fair | 8.42 | 9.3 |
| estimator_sens | code8 | prior=(1.0, 3.0),sigma=0.5 | fair_chain | 8.42 | 9.3 |
| estimator_sens | mixed8 | prior=(1.0, 3.0),sigma=0.5 | fair | 8.40 | 9.2 |
| estimator_sens | mixed8 | prior=(1.0, 3.0),sigma=0.5 | fair_chain | 8.49 | 8.8 |
| estimator_sens | pe4_4 | prior=(1.0, 3.0),sigma=0.5 | fair | 8.42 | 9.2 |
| estimator_sens | pe4_4 | prior=(1.0, 3.0),sigma=0.5 | fair_chain | 8.45 | 8.8 |
| estimator_sens | prose8 | prior=(1.0, 3.0),sigma=0.5 | fair | 8.14 | 9.5 |
| estimator_sens | prose8 | prior=(1.0, 3.0),sigma=0.5 | fair_chain | 8.14 | 9.5 |
| estimator_sens | code8 | prior=(1.0, 3.0),sigma=0.75 | fair | 8.33 | 9.9 |
| estimator_sens | code8 | prior=(1.0, 3.0),sigma=0.75 | fair_chain | 8.33 | 9.9 |
| estimator_sens | mixed8 | prior=(1.0, 3.0),sigma=0.75 | fair | 8.38 | 9.1 |
| estimator_sens | mixed8 | prior=(1.0, 3.0),sigma=0.75 | fair_chain | 8.47 | 8.8 |
| estimator_sens | pe4_4 | prior=(1.0, 3.0),sigma=0.75 | fair | 8.29 | 9.4 |
| estimator_sens | pe4_4 | prior=(1.0, 3.0),sigma=0.75 | fair_chain | 8.35 | 8.9 |
| estimator_sens | prose8 | prior=(1.0, 3.0),sigma=0.75 | fair | 8.03 | 9.6 |
| estimator_sens | prose8 | prior=(1.0, 3.0),sigma=0.75 | fair_chain | 8.03 | 9.6 |
| estimator_sens | code8 | prior=(1.0, 3.0),sigma=1.0 | fair | 8.18 | 9.6 |
| estimator_sens | code8 | prior=(1.0, 3.0),sigma=1.0 | fair_chain | 8.18 | 9.6 |
| estimator_sens | mixed8 | prior=(1.0, 3.0),sigma=1.0 | fair | 8.37 | 9.2 |
| estimator_sens | mixed8 | prior=(1.0, 3.0),sigma=1.0 | fair_chain | 8.46 | 8.8 |
| estimator_sens | pe4_4 | prior=(1.0, 3.0),sigma=1.0 | fair | 8.29 | 9.4 |
| estimator_sens | pe4_4 | prior=(1.0, 3.0),sigma=1.0 | fair_chain | 8.35 | 8.9 |
| estimator_sens | prose8 | prior=(1.0, 3.0),sigma=1.0 | fair | 8.03 | 9.6 |
| estimator_sens | prose8 | prior=(1.0, 3.0),sigma=1.0 | fair_chain | 8.03 | 9.6 |
| probe_sens | prose8 | root=24,rmax=48 | fair:probe_max_trials_root=48,probe_min_trials_root=24 | 8.65 | 8.6 |
| probe_sens | prose8 | root=24,rmax=96 | fair:probe_max_trials_root=96,probe_min_trials_root=24 | 8.44 | 8.9 |
| probe_sens | prose8 | root=48,rmax=48 | fair:probe_max_trials_root=48,probe_min_trials_root=48 | 8.62 | 8.9 |
| probe_sens | prose8 | root=48,rmax=96 | fair:probe_max_trials_root=96,probe_min_trials_root=48 | 8.23 | 9.3 |

## fast floor activation (floor reachable, 30s)
| t_row | policy | agg | worst | rows | minwin | below_sec |
|---|---|---:|---:|---:|---:|---:|
| t_row=0.001 | none | 744.2 | 93.03 | 8.0 | 930 | 0.00 |
| t_row=0.001 | uniform4 | 937.2 | 117.15 | 40.0 | 1165 | 0.00 |
| t_row=0.001 | ref | 945.1 | 113.34 | 46.2 | 1051 | 0.00 |
| t_row=0.001 | fair | 853.9 | 106.74 | 16.0 | 1066 | 0.00 |
| t_row=0.001 | fair_chain | 917.3 | 114.44 | 32.6 | 1111 | 0.00 |
| t_row=0.001 | fair_oracle | 765.4 | 95.68 | 9.1 | 944 | 0.00 |
| t_row=0.002 | none | 372.3 | 46.53 | 8.0 | 465 | 0.00 |
| t_row=0.002 | uniform4 | 468.6 | 58.58 | 40.0 | 580 | 0.00 |
| t_row=0.002 | ref | 473.7 | 53.91 | 46.1 | 476 | 0.00 |
| t_row=0.002 | fair | 427.1 | 53.38 | 16.0 | 532 | 0.00 |
| t_row=0.002 | fair_chain | 468.6 | 58.55 | 38.7 | 578 | 0.00 |
| t_row=0.002 | fair_oracle | 384.3 | 48.03 | 9.3 | 468 | 0.00 |
