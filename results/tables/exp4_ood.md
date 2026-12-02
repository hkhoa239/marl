Throughput (tasks/step)

| policy                                     |   id_test |   ood_agents |   ood_demand |   ood_map |   ood_noise |
|:-------------------------------------------|----------:|-------------:|-------------:|----------:|------------:|
| cong_hungarian                             |    0.1963 |     nan      |       0.3288 |    0.0973 |      0.179  |
| flow_traffic                               |    0.1977 |       0.5491 |       0.3507 |    0.0974 |      0.1813 |
| flow_unit                                  |    0.1972 |       0.5418 |       0.3518 |    0.0976 |      0.1809 |
| greedy                                     |    0.194  |       0.5246 |       0.348  |    0.096  |      0.1774 |
| hungarian                                  |    0.1973 |       0.545  |       0.3517 |    0.0974 |      0.1812 |
| hungarian_late                             |    0.1964 |     nan      |     nan      |  nan      |    nan      |
| hungarian_noreassign                       |    0.195  |       0.5357 |       0.3515 |    0.0961 |      0.1775 |
| local_swap:2000                            |    0.1967 |     nan      |       0.3278 |    0.0972 |      0.179  |
| marl:ippo:0                                |    0.1933 |     nan      |       0.3448 |    0.0956 |      0.1762 |
| marl:ippo:1                                |    0.1933 |     nan      |     nan      |  nan      |    nan      |
| marl:ippo:2                                |    0.1933 |     nan      |     nan      |  nan      |    nan      |
| marl:mappo:0                               |    0.1933 |     nan      |       0.3448 |    0.0956 |      0.1762 |
| marl:mappo:1                               |    0.1933 |     nan      |     nan      |  nan      |    nan      |
| marl:mappo:2                               |    0.1933 |     nan      |     nan      |  nan      |    nan      |
| marl:qmix:0                                |    0.1921 |     nan      |     nan      |  nan      |    nan      |
| marl:qmix:1                                |    0.1911 |     nan      |     nan      |  nan      |    nan      |
| marl:qmix:2                                |    0.1917 |     nan      |     nan      |  nan      |    nan      |
| marl:vdn:0                                 |    0.1729 |     nan      |     nan      |  nan      |    nan      |
| marl:vdn:1                                 |    0.1933 |     nan      |     nan      |  nan      |    nan      |
| marl:vdn:2                                 |    0.1536 |     nan      |     nan      |  nan      |    nan      |
| random                                     |    0.1811 |       0.4679 |       0.2237 |    0.0898 |      0.1549 |
| salt_lc:checkpoints/learned_cost/lc_s0.pkl |    0.1972 |       0.5442 |       0.3559 |    0.0974 |      0.1812 |
| salt_lc:checkpoints/learned_cost/lc_s1.pkl |    0.1973 |     nan      |     nan      |  nan      |    nan      |
| salt_lc:checkpoints/learned_cost/lc_s2.pkl |    0.1969 |     nan      |     nan      |  nan      |    nan      |
| sbo:CEM:direct:256:20                      |    0.1578 |     nan      |     nan      |  nan      |    nan      |
| sbo:MBD:direct:256:20                      |    0.1893 |     nan      |     nan      |  nan      |    nan      |
| sbo:MBD:priority:256:20                    |    0.1964 |     nan      |     nan      |  nan      |    nan      |
| sbo:SA:direct:256:20                       |    0.1645 |     nan      |     nan      |  nan      |    nan      |
| sinkhorn                                   |    0.1973 |       0.5418 |       0.3544 |    0.0974 |      0.1803 |
| tp                                         |    0.1926 |       0.5126 |       0.3536 |    0.0948 |      0.1759 |
| tpts                                       |    0.1974 |       0.543  |       0.3516 |    0.0974 |      0.1814 |

Average flow time (completed tasks)

| policy                                     |   id_test |   ood_agents |   ood_demand |   ood_map |   ood_noise |
|:-------------------------------------------|----------:|-------------:|-------------:|----------:|------------:|
| cong_hungarian                             |      25.6 |        nan   |         31.9 |      50.5 |        32.7 |
| flow_traffic                               |      25.5 |         26.6 |         51.4 |      51.8 |        34.5 |
| flow_unit                                  |      25.7 |         26.9 |         51.8 |      51.8 |        34.5 |
| greedy                                     |      27.3 |         29.3 |         56.1 |      55.4 |        37.5 |
| hungarian                                  |      25.7 |         26.9 |         55.5 |      51.7 |        34.4 |
| hungarian_late                             |      25.5 |        nan   |        nan   |     nan   |       nan   |
| hungarian_noreassign                       |      27.3 |         28.8 |         56.3 |      55.1 |        36.9 |
| local_swap:2000                            |      25.6 |        nan   |         32.1 |      50.7 |        32.8 |
| marl:ippo:0                                |      28   |        nan   |         55.6 |      55.4 |        37.1 |
| marl:ippo:1                                |      28   |        nan   |        nan   |     nan   |       nan   |
| marl:ippo:2                                |      28   |        nan   |        nan   |     nan   |       nan   |
| marl:mappo:0                               |      28   |        nan   |         55.6 |      55.4 |        37.1 |
| marl:mappo:1                               |      28   |        nan   |        nan   |     nan   |       nan   |
| marl:mappo:2                               |      28   |        nan   |        nan   |     nan   |       nan   |
| marl:qmix:0                                |      28.5 |        nan   |        nan   |     nan   |       nan   |
| marl:qmix:1                                |      27.9 |        nan   |        nan   |     nan   |       nan   |
| marl:qmix:2                                |      27.8 |        nan   |        nan   |     nan   |       nan   |
| marl:vdn:0                                 |      40.7 |        nan   |        nan   |     nan   |       nan   |
| marl:vdn:1                                 |      28   |        nan   |        nan   |     nan   |       nan   |
| marl:vdn:2                                 |      49.9 |        nan   |        nan   |     nan   |       nan   |
| random                                     |      37.8 |         43.9 |         72.7 |      73.7 |        50.3 |
| salt_lc:checkpoints/learned_cost/lc_s0.pkl |      25.7 |         26.9 |         53.2 |      51.7 |        34.4 |
| salt_lc:checkpoints/learned_cost/lc_s1.pkl |      25.8 |        nan   |        nan   |     nan   |       nan   |
| salt_lc:checkpoints/learned_cost/lc_s2.pkl |      25.7 |        nan   |        nan   |     nan   |       nan   |
| sbo:CEM:direct:256:20                      |      41.1 |        nan   |        nan   |     nan   |       nan   |
| sbo:MBD:direct:256:20                      |      29.2 |        nan   |        nan   |     nan   |       nan   |
| sbo:MBD:priority:256:20                    |      25.7 |        nan   |        nan   |     nan   |       nan   |
| sbo:SA:direct:256:20                       |      39   |        nan   |        nan   |     nan   |       nan   |
| sinkhorn                                   |      25.9 |         27   |         52.9 |      52.1 |        34.6 |
| tp                                         |      29.4 |         34.6 |         56.9 |      59   |        39   |
| tpts                                       |      25.8 |         27   |         55.7 |      52.1 |        34.8 |

Deadline miss rate

| policy                                     |   id_test |   ood_agents |   ood_demand |   ood_map |   ood_noise |
|:-------------------------------------------|----------:|-------------:|-------------:|----------:|------------:|
| cong_hungarian                             |     0.093 |      nan     |        0.413 |     0.074 |       0.198 |
| flow_traffic                               |     0.102 |        0.099 |        0.559 |     0.086 |       0.227 |
| flow_unit                                  |     0.105 |        0.106 |        0.561 |     0.085 |       0.227 |
| greedy                                     |     0.12  |        0.138 |        0.597 |     0.094 |       0.279 |
| hungarian                                  |     0.104 |        0.104 |        0.591 |     0.083 |       0.224 |
| hungarian_late                             |     0.091 |      nan     |      nan     |   nan     |     nan     |
| hungarian_noreassign                       |     0.12  |        0.122 |        0.596 |     0.095 |       0.269 |
| local_swap:2000                            |     0.092 |      nan     |        0.419 |     0.074 |       0.2   |
| marl:ippo:0                                |     0.153 |      nan     |        0.604 |     0.125 |       0.289 |
| marl:ippo:1                                |     0.153 |      nan     |      nan     |   nan     |     nan     |
| marl:ippo:2                                |     0.153 |      nan     |      nan     |   nan     |     nan     |
| marl:mappo:0                               |     0.153 |      nan     |        0.604 |     0.125 |       0.289 |
| marl:mappo:1                               |     0.153 |      nan     |      nan     |   nan     |     nan     |
| marl:mappo:2                               |     0.153 |      nan     |      nan     |   nan     |     nan     |
| marl:qmix:0                                |     0.165 |      nan     |      nan     |   nan     |     nan     |
| marl:qmix:1                                |     0.163 |      nan     |      nan     |   nan     |     nan     |
| marl:qmix:2                                |     0.153 |      nan     |      nan     |   nan     |     nan     |
| marl:vdn:0                                 |     0.383 |      nan     |      nan     |   nan     |     nan     |
| marl:vdn:1                                 |     0.153 |      nan     |      nan     |   nan     |     nan     |
| marl:vdn:2                                 |     0.53  |      nan     |      nan     |   nan     |     nan     |
| random                                     |     0.279 |        0.306 |        0.814 |     0.227 |       0.487 |
| salt_lc:checkpoints/learned_cost/lc_s0.pkl |     0.102 |        0.103 |        0.571 |     0.083 |       0.228 |
| salt_lc:checkpoints/learned_cost/lc_s1.pkl |     0.106 |      nan     |      nan     |   nan     |     nan     |
| salt_lc:checkpoints/learned_cost/lc_s2.pkl |     0.107 |      nan     |      nan     |   nan     |     nan     |
| sbo:CEM:direct:256:20                      |     0.402 |      nan     |      nan     |   nan     |     nan     |
| sbo:MBD:direct:256:20                      |     0.146 |      nan     |      nan     |   nan     |     nan     |
| sbo:MBD:priority:256:20                    |     0.091 |      nan     |      nan     |   nan     |     nan     |
| sbo:SA:direct:256:20                       |     0.365 |      nan     |      nan     |   nan     |     nan     |
| sinkhorn                                   |     0.11  |        0.109 |        0.568 |     0.089 |       0.235 |
| tp                                         |     0.137 |        0.178 |        0.601 |     0.107 |       0.3   |
| tpts                                       |     0.106 |        0.107 |        0.593 |     0.091 |       0.235 |
