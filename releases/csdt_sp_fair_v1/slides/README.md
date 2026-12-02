# Slides

`slides.tex` is a Beamer deck (Metropolis theme, 16:9) with four slides:

1. the problem;
2. the objective;
3. related work;
4. evaluation data and metrics.

Build:

```bash
envs/main/bin/python slides/make_gridworld.py   # regenerates gridworld.tex (slide 1 figure) from the paper's example
cd slides && pdflatex slides && pdflatex slides
```

The slide-1 gridworld is the real instance behind Figure 1 of the ICML draft (bottleneck map, candidate
`fig_idx` in `reports/icml/figures/example_instance.json`, chosen by a rule that ignores outcomes). It shows
the distance-based assignment, the robots' shortest paths, and their head-on meeting at the doorway. The
interaction-aware choice comes from the simulator-blind CSDT-SP (it is never told the noise level). The
realised step counts (92.3 vs 91.4, 64 noise seeds at slip 0.1) come from that simulation
(`gridworld_numbers.json`).
