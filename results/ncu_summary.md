| Kernel | Time (µs, base clock) | Compute % | Memory % | DRAM % | Achieved occ. % | Theoretical occ. % | Top stalls (cycles/instr) | Bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| add_rmsnorm | 538.5 | 4.3 | 93.3 | 93.3 | 89.6 | 100.0 | long_scoreboard 143.6; barrier 36.7 | memory-bound |
| attn_v1 | 2300.4 | 23.8 | 23.5 | 2.3 | 11.0 | 12.5 | long_scoreboard 1.4; wait 1.1 | latency-bound |
| attn_v2_tile_rescale | 2014.6 | 26.8 | 26.8 | 2.6 | 13.5 | 16.7 | long_scoreboard 2.1; wait 1.5 | latency-bound |
| attn_v3_coalesced_qo | 2254.4 | 24.1 | 24.1 | 2.3 | 10.9 | 12.5 | long_scoreboard 2.2; wait 1.5 | latency-bound |
| rmsnorm | 243.6 | 8.2 | 93.3 | 93.3 | 85.6 | 100.0 | long_scoreboard 98.5; barrier 15.3 | memory-bound |
| softmax_3pass | 1126.3 | 17.1 | 93.4 | 93.4 | 89.6 | 100.0 | long_scoreboard 42.4; barrier 13.4 | memory-bound |
| softmax_online | 1122.5 | 25.2 | 93.6 | 93.6 | 89.8 | 100.0 | long_scoreboard 32.0; barrier 4.6 | memory-bound |
