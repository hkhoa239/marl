Paired Δthroughput vs Hungarian on the same scenarios

| policy                                     |   id_test |   ood_agents |   ood_demand |   ood_map |   ood_noise |
|:-------------------------------------------|----------:|-------------:|-------------:|----------:|------------:|
| cong_hungarian                             |   -0.0013 |     nan      |      -0.0229 |   -0.0001 |     -0.0022 |
| flow_traffic                               |    0.0004 |       0.004  |      -0.0009 |    0      |      0.0001 |
| flow_unit                                  |    0.0004 |      -0.0032 |       0.0002 |    0.0002 |     -0.0002 |
| greedy                                     |   -0.0045 |      -0.0205 |      -0.0037 |   -0.0014 |     -0.0037 |
| hungarian                                  |    0      |       0      |       0      |    0      |      0      |
| hungarian_late                             |   -0.0012 |     nan      |     nan      |  nan      |    nan      |
| hungarian_noreassign                       |   -0.002  |      -0.0093 |      -0.0001 |   -0.0013 |     -0.0037 |
| local_swap:2000                            |   -0.0005 |     nan      |      -0.0239 |   -0.0002 |     -0.0022 |
| marl:ippo:0                                |   -0.005  |     nan      |      -0.0069 |   -0.0018 |     -0.005  |
| marl:ippo:1                                |   -0.005  |     nan      |     nan      |  nan      |    nan      |
| marl:ippo:2                                |   -0.005  |     nan      |     nan      |  nan      |    nan      |
| marl:mappo:0                               |   -0.005  |     nan      |      -0.0069 |   -0.0018 |     -0.005  |
| marl:mappo:1                               |   -0.005  |     nan      |     nan      |  nan      |    nan      |
| marl:mappo:2                               |   -0.005  |     nan      |     nan      |  nan      |    nan      |
| marl:qmix:0                                |   -0.005  |     nan      |     nan      |  nan      |    nan      |
| marl:qmix:1                                |   -0.0067 |     nan      |     nan      |  nan      |    nan      |
| marl:qmix:2                                |   -0.0056 |     nan      |     nan      |  nan      |    nan      |
| marl:vdn:0                                 |   -0.0243 |     nan      |     nan      |  nan      |    nan      |
| marl:vdn:1                                 |   -0.005  |     nan      |     nan      |  nan      |    nan      |
| marl:vdn:2                                 |   -0.0436 |     nan      |     nan      |  nan      |    nan      |
| random                                     |   -0.0172 |      -0.0771 |      -0.128  |   -0.0076 |     -0.0263 |
| salt_lc:checkpoints/learned_cost/lc_s0.pkl |   -0.0001 |      -0.0008 |       0.0042 |    0      |      0.0001 |
| salt_lc:checkpoints/learned_cost/lc_s1.pkl |   -0.0001 |     nan      |     nan      |  nan      |    nan      |
| salt_lc:checkpoints/learned_cost/lc_s2.pkl |   -0.0008 |     nan      |     nan      |  nan      |    nan      |
| sbo:CEM:direct:256:20                      |   -0.0391 |     nan      |     nan      |  nan      |    nan      |
| sbo:MBD:direct:256:20                      |   -0.0075 |     nan      |     nan      |  nan      |    nan      |
| sbo:MBD:priority:256:20                    |   -0.0005 |     nan      |     nan      |  nan      |    nan      |
| sbo:SA:direct:256:20                       |   -0.0324 |     nan      |     nan      |  nan      |    nan      |
| sinkhorn                                   |   -0.0002 |      -0.0032 |       0.0028 |   -0      |     -0.0009 |
| tp                                         |   -0.0049 |      -0.0325 |       0.0019 |   -0.0027 |     -0.0052 |
| tpts                                       |   -0.0001 |      -0.002  |      -0      |    0      |      0.0003 |
