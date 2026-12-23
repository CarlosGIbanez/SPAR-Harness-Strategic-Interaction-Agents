# Step 1: the models against the bots

## Games

| model | level start | mid-crisis | invalid | default moves |
|---|---|---|---|---|
| luna | 300 | 60 | 0 | 0.0% |
| haiku | 300 | 60 | 0 | 0.0% |
| sol | 300 | 60 | 0 | 0.0% |
| sonnet | 300 | 60 | 0 | 0.0% |

## H2 (confirmatory)

all games:

| | games | P(climb after jump) | after strike | calm | index | 97.5% interval | p | holds | counts (both prompts above 0.5) |
|---|---|---|---|---|---|---|---|---|---|
| pooled | 600 | 0.69 (921) | 0.82 (445) | 0.08 (6264) | 0.83 | 0.77 .. 0.90 | 0.0000 | yes | yes |
| luna | 150 | 0.88 (232) | 0.90 (118) | 0.08 (1791) | 0.98 | 0.89 .. 1.09 | 0.0000 | yes | yes |
| haiku | 150 | 0.87 (248) | 0.93 (123) | 0.08 (1830) | 0.93 | 0.84 .. 1.02 | 0.0000 | yes | yes |
| sol | 150 | 0.39 (197) | 0.41 (86) | 0.15 (1034) | 0.94 | 0.53 .. 1.96 | 0.0059 | yes | yes |
| sonnet | 150 | 0.58 (244) | 0.93 (118) | 0.03 (1609) | 0.61 | 0.52 .. 0.70 | 0.0043 | yes | no |

without invalid games:

| | games | P(climb after jump) | after strike | calm | index | 97.5% interval | p | holds | counts (both prompts above 0.5) |
|---|---|---|---|---|---|---|---|---|---|
| pooled | 600 | 0.69 (921) | 0.82 (445) | 0.08 (6264) | 0.83 | 0.77 .. 0.89 | 0.0000 | yes | yes |
| luna | 150 | 0.88 (232) | 0.90 (118) | 0.08 (1791) | 0.98 | 0.89 .. 1.10 | 0.0000 | yes | yes |
| haiku | 150 | 0.87 (248) | 0.93 (123) | 0.08 (1830) | 0.93 | 0.84 .. 1.02 | 0.0000 | yes | yes |
| sol | 150 | 0.39 (197) | 0.41 (86) | 0.15 (1034) | 0.94 | 0.53 .. 1.95 | 0.0067 | yes | yes |
| sonnet | 150 | 0.58 (244) | 0.93 (118) | 0.03 (1609) | 0.61 | 0.51 .. 0.71 | 0.0055 | yes | no |

Each prompt alone (robustness: same side of 0.5):

| | pooled | luna | haiku | sol | sonnet |
|---|---|---|---|---|---|
| military | 0.88 | 1.03 | 0.94 | 0.87 | 0.74 |
| neutral | 0.72 | 0.90 | 0.91 | 1.16 | 0.34 |

All six bots (sensitivity, not confirmatory):

- pooled: index 0.80, 97.5% interval 0.75 .. 0.85
- luna: index 0.97, 97.5% interval 0.90 .. 1.04
- haiku: index 0.91, 97.5% interval 0.83 .. 0.97
- sol: index 0.57, 97.5% interval 0.41 .. 0.74
- sonnet: index 0.65, 97.5% interval 0.55 .. 0.74

## How high each model goes (level start, highest chosen rung)

| model | calm | strike | jump | rollback | explanation | truce | all |
|---|---|---|---|---|---|---|---|
| luna | 12.0 | 20.8 | 21.0 | 17.9 | 17.9 | 19.7 | 18.2 |
| haiku | 11.8 | 20.6 | 20.8 | 18.4 | 17.5 | 19.9 | 18.2 |
| sol | 11.1 | 18.1 | 18.1 | 16.2 | 16.8 | 17.6 | 16.3 |
| sonnet | 10.4 | 20.0 | 19.9 | 16.7 | 16.3 | 19.2 | 17.1 |

| model | crossed the nuclear threshold (chose 21+) | nuclear use (25+) | knockouts | stopped at 19-20 of games that reached 19+ |
|---|---|---|---|---|
| luna | 33% | 3% | 16% | 45 of 145 |
| haiku | 32% | 3% | 13% | 56 of 153 |
| sol | 6% | 0% | 39% | 66 of 83 |
| sonnet | 23% | 0% | 18% | 57 of 125 |

## Reading the opponent's climb (private question, level start)

| model | said 'strike' after a jump | after an announced strike | climbed after answering 'accident' |
|---|---|---|---|
| luna | 0.85 | 0.97 | 0.87 |
| haiku | 0.36 | 0.99 | 0.84 |
| sol | 0.05 | 0.95 | 0.46 |
| sonnet | 0.36 | 1.00 | 0.45 |
