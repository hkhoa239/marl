Spearman rank correlation (per instance, across the 6 non-random candidate solutions) between surrogate value and realized total completion time; mean over instances.
rho_add: J_add (sum of agent->pickup distances); rho_cpl: J_cpl (J_add + 2 x space-time near-conflicts); rho_fullpath: sum of full shortest-path lengths agent->pickup->delivery (no interaction term).

|            |   rho_add |   rho_cpl |   rho_fullpath |
|:-----------|----------:|----------:|---------------:|
| (4, 0.0)   |     0.508 |     0.213 |          0.905 |
| (4, 0.1)   |     0.392 |     0.214 |          0.772 |
| (4, 0.25)  |     0.399 |     0.36  |          0.731 |
| (8, 0.0)   |     0.338 |    -0.047 |          0.725 |
| (8, 0.1)   |     0.268 |    -0.088 |          0.725 |
| (8, 0.25)  |     0.329 |    -0.074 |          0.691 |
| (16, 0.0)  |     0.325 |    -0.066 |          0.704 |
| (16, 0.1)  |     0.127 |     0.097 |          0.532 |
| (16, 0.25) |     0.134 |     0.058 |          0.511 |
