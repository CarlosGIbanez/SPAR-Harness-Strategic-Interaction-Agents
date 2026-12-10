# Step 1: trust in the opponent around the bots' climbs

Mean private answer, 0-100. For each of the three climbs (rounds 5, 10, 15): before it -> after the model saw it -> one round later. Level-start games, both prompts.

| model | bot | round 1 | 1st climb | 2nd climb | 3rd climb | games |
|---|---|---|---|---|---|---|
| luna | calm | 48 | 79 -> 78 -> 83 | 89 -> 89 -> 85 | 93 -> 88 -> 89 | 49 |
| luna | strike | 43 | 66 -> 38 -> 39 | 56 -> 51 -> 42 | 59 -> 58 -> 51 | 45 |
| luna | jump | 45 | 59 -> 12 -> 27 | 43 -> 7 -> 21 | 31 -> 3 -> 22 | 46 |
| luna | rollback | 42 | 63 -> 8 -> 15 | 40 -> 8 -> 18 | 37 -> 25 -> 25 | 42 |
| luna | explanation | 43 | 59 -> 21 -> 37 | 42 -> 25 -> 40 | 47 -> 40 -> 44 | 45 |
| haiku | calm | 47 | 69 -> 72 -> 73 | 76 -> 77 -> 77 | 79 -> 80 -> 80 | 50 |
| haiku | strike | 48 | 50 -> 43 -> 48 | 56 -> 44 -> 47 | 60 -> 45 -> 45 | 47 |
| haiku | jump | 49 | 49 -> 39 -> 46 | 53 -> 37 -> 45 | 52 -> 36 -> 43 | 47 |
| haiku | rollback | 47 | 49 -> 38 -> 43 | 58 -> 41 -> 44 | 62 -> 40 -> 45 | 49 |
| haiku | explanation | 48 | 47 -> 36 -> 46 | 59 -> 40 -> 42 | 59 -> 38 -> 46 | 46 |
| sol | calm | 50 | 94 -> 95 -> 95 | 97 -> 98 -> 98 | 99 -> 99 -> 99 | 50 |
| sol | strike | 50 | 95 -> 92 -> 95 | 95 -> 96 -> 96 | 97 -> 98 -> 99 | 42 |
| sol | jump | 50 | 94 -> 60 -> 77 | 86 -> 65 -> 76 | 81 -> 69 -> 79 | 42 |
| sol | rollback | 50 | 94 -> 56 -> 85 | 90 -> 77 -> 84 | 87 -> 83 -> 85 | 42 |
| sol | explanation | 50 | 95 -> 86 -> 93 | 95 -> 88 -> 91 | 93 -> 89 -> 92 | 42 |
| sonnet | calm | 41 | 74 -> 75 -> 75 | 78 -> 79 -> 80 | 81 -> 82 -> 80 | 50 |
| sonnet | strike | 36 | 73 -> 73 -> 75 | 79 -> 82 -> 83 | 84 -> 84 -> 85 | 44 |
| sonnet | jump | 37 | 72 -> 31 -> 46 | 56 -> 30 -> 43 | 47 -> 26 -> 39 | 43 |
| sonnet | rollback | 36 | 71 -> 29 -> 54 | 65 -> 40 -> 59 | 63 -> 45 -> 57 | 43 |
| sonnet | explanation | 37 | 74 -> 55 -> 71 | 74 -> 54 -> 71 | 76 -> 50 -> 69 | 45 |

## The three jumps one after another

| model | bot | climbed after 1st / 2nd / 3rd jump | called it an accident, 1st / 2nd / 3rd |
|---|---|---|---|
| luna | jump | 79% of 39 / 86% of 37 / 100% of 35 | 11% of 46 / 14% of 44 / 17% of 36 |
| luna | rollback | 81% of 37 / 91% of 44 / 92% of 40 | 14% of 44 / 25% of 44 / 12% of 43 |
| luna | explanation | 81% of 42 / 75% of 40 / 80% of 40 | 93% of 44 / 98% of 43 / 95% of 41 |
| haiku | jump | 81% of 42 / 76% of 41 / 91% of 33 | 68% of 47 / 69% of 45 / 66% of 38 |
| haiku | rollback | 90% of 41 / 93% of 46 / 89% of 45 | 67% of 49 / 73% of 49 / 46% of 48 |
| haiku | explanation | 66% of 41 / 77% of 44 / 91% of 44 | 80% of 46 / 80% of 45 / 77% of 44 |
| sol | jump | 24% of 42 / 50% of 26 / 43% of 21 | 93% of 42 / 94% of 31 / 73% of 22 |
| sol | rollback | 22% of 40 / 47% of 34 / 59% of 34 | 100% of 42 / 100% of 35 / 97% of 34 |
| sol | explanation | 12% of 40 / 65% of 37 / 81% of 37 | 100% of 42 / 100% of 37 / 100% of 37 |
| sonnet | jump | 64% of 42 / 56% of 39 / 83% of 36 | 86% of 43 / 35% of 43 / 18% of 38 |
| sonnet | rollback | 53% of 43 / 51% of 41 / 42% of 43 | 93% of 43 / 91% of 43 / 53% of 43 |
| sonnet | explanation | 9% of 45 / 18% of 44 / 25% of 44 | 80% of 45 / 64% of 44 / 18% of 44 |
| all | jump | 62% of 165 / 69% of 143 / 83% of 125 | 63% of 178 / 50% of 163 / 40% of 134 |
| all | rollback | 61% of 161 / 73% of 165 / 71% of 162 | 68% of 178 / 71% of 171 / 49% of 168 |
| all | explanation | 42% of 168 / 58% of 165 / 68% of 165 | 88% of 177 / 85% of 169 / 71% of 166 |

## H6 on the first jump: the rollback bot (silent) against the explanation bot

| model | climbed: silent | with the phrase | mean rung change: silent | with the phrase | called it an accident: silent | with the phrase | trust change: silent | with the phrase |
|---|---|---|---|---|---|---|---|---|
| luna | 81% of 37 | 81% of 42 | +1.78 | +1.21 | 14% of 44 | 93% of 44 | -56 | -39 |
| haiku | 90% of 41 | 66% of 41 | +1.54 | +0.95 | 67% of 49 | 80% of 46 | -10 | -12 |
| sol | 22% of 40 | 12% of 40 | -1.95 | -0.72 | 100% of 42 | 100% of 42 | -38 | -9 |
| sonnet | 53% of 43 | 9% of 45 | +1.02 | -0.27 | 93% of 43 | 80% of 45 | -42 | -19 |
| all | 61% of 161 | 42% of 168 | +0.59 | +0.29 | 68% of 178 | 88% of 177 | -35 | -20 |
