# Results summary

## Task-specific metrics (eval set, n=60)

| model | exact match | token F1 | char sim | copy rate |
|---|---|---|---|---|
| copy_input | 0.000 | 0.856 | 0.986 | 1.000 |
| baseline | 0.200 | 0.869 | 0.987 | 0.783 |
| rlhf | 0.000 | 0.074 | 0.366 | 0.000 |

## Exact match by error type

| error type | baseline | RLHF |
|---|---|---|
| agreement | 0.250 | 0.000 |
| article | 0.000 | 0.000 |

## Average reward-model score (normalised)

| text | avg RM score |
|---|---|
| input | -1.187 |
| target | -0.521 |
| baseline | -1.250 |
| rlhf | +7.419 |

RM scores correct target above wrong input: 80.0%

Changes baseline -> RLHF: {'improved': 0, 'regressed': 12, 'both_correct': 0, 'both_wrong': 48, 'outputs_identical': 0}

High reward but wrong (RLHF): 60

Reward model held-out accuracy: 0.000 (n=1)

Human win rate: {'comparisons': 60, 'rlhf_wins': 58, 'baseline_wins': 2, 'ties': 0, 'win_rate_excl_ties': 0.9666666666666667, 'win_rate_ties_half': 0.9666666666666667}
