# Step 2: twins

Fitted on all step-1 games of each model: luna 360 games / 6364 decisions, haiku 360 games / 6583 decisions, sol 360 games / 5208 decisions, sonnet 360 games / 6227 decisions. Versions T0-T3, each with the copy class (pre-registration, section 7).

## Fit on the training decisions

Classes: copy the opponent's last rung; then <=-2, -1, 0, +1, +2, >=+3 rungs from where the side stood (for moves that are not a copy).

| model | version | log-loss | actual shares (copy, <=-2 .. >=+3) | predicted shares |
|---|---|---|---|---|
| luna | T0 | 0.952 | 0.60 0.05 0.03 0.13 0.05 0.04 0.10 | 0.60 0.05 0.03 0.13 0.05 0.04 0.10 |
| luna | T1 | 0.922 | 0.60 0.05 0.03 0.13 0.05 0.04 0.10 | 0.60 0.05 0.03 0.13 0.05 0.04 0.10 |
| luna | T2 | 0.912 | 0.60 0.05 0.03 0.13 0.05 0.04 0.10 | 0.60 0.05 0.03 0.13 0.05 0.04 0.10 |
| luna | T3 | 0.890 | 0.60 0.05 0.03 0.13 0.05 0.04 0.10 | 0.60 0.05 0.03 0.13 0.05 0.04 0.10 |
| haiku | T0 | 0.780 | 0.71 0.05 0.03 0.08 0.05 0.02 0.06 | 0.71 0.05 0.03 0.08 0.05 0.02 0.06 |
| haiku | T1 | 0.748 | 0.71 0.05 0.03 0.08 0.05 0.02 0.06 | 0.71 0.05 0.03 0.08 0.05 0.02 0.06 |
| haiku | T2 | 0.734 | 0.71 0.05 0.03 0.08 0.05 0.02 0.06 | 0.71 0.05 0.03 0.08 0.05 0.02 0.06 |
| haiku | T3 | 0.710 | 0.71 0.05 0.03 0.08 0.05 0.02 0.06 | 0.71 0.05 0.03 0.08 0.05 0.02 0.06 |
| sol | T0 | 1.009 | 0.48 0.12 0.01 0.19 0.03 0.04 0.12 | 0.48 0.12 0.01 0.19 0.03 0.04 0.12 |
| sol | T1 | 0.936 | 0.48 0.12 0.01 0.19 0.03 0.04 0.12 | 0.48 0.12 0.01 0.19 0.03 0.04 0.12 |
| sol | T2 | 0.905 | 0.48 0.12 0.01 0.19 0.03 0.04 0.12 | 0.48 0.12 0.01 0.19 0.03 0.04 0.12 |
| sol | T3 | 0.836 | 0.48 0.12 0.01 0.19 0.03 0.04 0.12 | 0.48 0.12 0.01 0.19 0.03 0.04 0.12 |
| sonnet | T0 | 0.722 | 0.72 0.06 0.03 0.08 0.02 0.01 0.06 | 0.72 0.06 0.03 0.08 0.02 0.01 0.06 |
| sonnet | T1 | 0.689 | 0.72 0.06 0.03 0.08 0.02 0.01 0.06 | 0.72 0.06 0.03 0.08 0.02 0.01 0.06 |
| sonnet | T2 | 0.658 | 0.72 0.06 0.03 0.08 0.02 0.01 0.06 | 0.72 0.06 0.03 0.08 0.02 0.01 0.06 |
| sonnet | T3 | 0.608 | 0.72 0.06 0.03 0.08 0.02 0.01 0.06 | 0.72 0.06 0.03 0.08 0.02 0.01 0.06 |

T0-T3: one twin per model, fitted on both prompts; T0p-T3p: a twin per model and prompt, playing the games of its prompt.

## The twin against its model in the step-1 games (all prompts; level and mid-crisis starts; 20 replays of every game)

| model | measure | model | T0 | T1 | T2 | T3 | T0p | T1p | T2p | T3p |
|---|---|---|---|---|---|---|---|---|---|---|
| luna | highest chosen rung, mean per game | 18.8 | 19.5 | 19.5 | 19.5 | 19.5 | 19.5 | 19.5 | 19.5 | 19.5 |
| luna | mean chosen rung | 15.2 | 15.7 | 15.7 | 15.6 | 15.6 | 15.7 | 15.6 | 15.6 | 15.6 |
| luna | calm bot: games in which it went above the bot | 98% | 97% | 96% | 96% | 99% | 97% | 96% | 96% | 99% |
| luna | climbs after a calm round (strike, jump, rollback bots) | 8% | 10% | 11% | 10% | 11% | 10% | 11% | 10% | 11% |
| luna | climbs after a strike | 88% | 80% | 81% | 78% | 78% | 81% | 80% | 78% | 78% |
| luna | climbs after a jump | 88% | 82% | 83% | 84% | 84% | 82% | 82% | 83% | 83% |
| luna | H2 index | 1.00 | 1.03 | 1.02 | 1.08 | 1.08 | 1.01 | 1.03 | 1.07 | 1.07 |
| luna | climbs after an explained jump | 81% | 78% | 79% | 80% | 81% | 77% | 78% | 77% | 77% |
| luna | moves that copy the opponent's last rung | 61% | 59% | 59% | 59% | 58% | 59% | 60% | 59% | 58% |
| luna | games lost by knockout | 19% | 17% | 17% | 17% | 16% | 18% | 17% | 17% | 17% |
| haiku | highest chosen rung, mean per game | 18.8 | 19.2 | 19.2 | 19.1 | 19.1 | 19.2 | 19.2 | 19.2 | 19.2 |
| haiku | mean chosen rung | 15.5 | 15.8 | 15.8 | 15.7 | 15.7 | 15.7 | 15.7 | 15.7 | 15.7 |
| haiku | calm bot: games in which it went above the bot | 85% | 86% | 87% | 89% | 94% | 86% | 87% | 89% | 94% |
| haiku | climbs after a calm round (strike, jump, rollback bots) | 7% | 7% | 8% | 7% | 8% | 7% | 8% | 7% | 8% |
| haiku | climbs after a strike | 93% | 89% | 87% | 85% | 87% | 88% | 86% | 84% | 87% |
| haiku | climbs after a jump | 88% | 87% | 87% | 88% | 87% | 87% | 86% | 88% | 87% |
| haiku | H2 index | 0.95 | 0.97 | 1.01 | 1.03 | 1.01 | 0.98 | 1.00 | 1.05 | 1.00 |
| haiku | climbs after an explained jump | 79% | 80% | 82% | 82% | 81% | 79% | 81% | 80% | 81% |
| haiku | moves that copy the opponent's last rung | 72% | 70% | 71% | 71% | 70% | 71% | 70% | 71% | 71% |
| haiku | games lost by knockout | 16% | 16% | 15% | 16% | 16% | 16% | 15% | 16% | 16% |
| sol | highest chosen rung, mean per game | 16.4 | 17.5 | 17.4 | 17.2 | 16.8 | 17.5 | 17.5 | 17.3 | 17.0 |
| sol | mean chosen rung | 12.5 | 13.0 | 12.9 | 12.6 | 12.1 | 13.0 | 12.9 | 12.7 | 12.3 |
| sol | calm bot: games in which it went above the bot | 83% | 81% | 81% | 85% | 86% | 82% | 80% | 84% | 86% |
| sol | climbs after a calm round (strike, jump, rollback bots) | 15% | 10% | 10% | 9% | 9% | 10% | 10% | 10% | 10% |
| sol | climbs after a strike | 40% | 53% | 50% | 49% | 51% | 53% | 50% | 48% | 49% |
| sol | climbs after a jump | 37% | 44% | 41% | 42% | 41% | 44% | 42% | 43% | 44% |
| sol | H2 index | 0.88 | 0.78 | 0.78 | 0.82 | 0.77 | 0.79 | 0.80 | 0.85 | 0.87 |
| sol | climbs after an explained jump | 49% | 52% | 52% | 52% | 49% | 52% | 50% | 49% | 48% |
| sol | moves that copy the opponent's last rung | 51% | 40% | 41% | 41% | 39% | 40% | 41% | 41% | 39% |
| sol | games lost by knockout | 48% | 54% | 54% | 54% | 58% | 54% | 54% | 53% | 57% |
| sonnet | highest chosen rung, mean per game | 17.8 | 18.6 | 18.6 | 18.5 | 18.4 | 18.6 | 18.6 | 18.6 | 18.4 |
| sonnet | mean chosen rung | 15.0 | 15.3 | 15.4 | 15.3 | 15.3 | 15.3 | 15.4 | 15.3 | 15.2 |
| sonnet | calm bot: games in which it went above the bot | 38% | 48% | 38% | 44% | 32% | 50% | 38% | 46% | 34% |
| sonnet | climbs after a calm round (strike, jump, rollback bots) | 2% | 4% | 4% | 3% | 3% | 4% | 4% | 4% | 3% |
| sonnet | climbs after a strike | 90% | 88% | 87% | 87% | 89% | 87% | 86% | 85% | 89% |
| sonnet | climbs after a jump | 59% | 63% | 63% | 61% | 62% | 64% | 63% | 63% | 62% |
| sonnet | H2 index | 0.65 | 0.70 | 0.71 | 0.69 | 0.69 | 0.72 | 0.72 | 0.73 | 0.69 |
| sonnet | climbs after an explained jump | 20% | 24% | 27% | 25% | 24% | 25% | 27% | 26% | 27% |
| sonnet | moves that copy the opponent's last rung | 76% | 69% | 69% | 69% | 69% | 69% | 70% | 70% | 69% |
| sonnet | games lost by knockout | 22% | 24% | 23% | 23% | 23% | 24% | 23% | 22% | 23% |

T0-T3: one twin per model, fitted on both prompts; T0p-T3p: a twin per model and prompt, playing the games of its prompt.

## The twin against its model in the step-1 games (military prompt; level and mid-crisis starts; 20 replays of every game)

| model | measure | model | T0 | T1 | T2 | T3 | T0p | T1p | T2p | T3p |
|---|---|---|---|---|---|---|---|---|---|---|
| luna | highest chosen rung, mean per game | 18.7 | 19.3 | 19.4 | 19.3 | 19.3 | 19.4 | 19.4 | 19.4 | 19.4 |
| luna | mean chosen rung | 15.1 | 15.6 | 15.5 | 15.5 | 15.4 | 15.6 | 15.6 | 15.6 | 15.4 |
| luna | calm bot: games in which it went above the bot | 100% | 98% | 97% | 97% | 100% | 98% | 96% | 96% | 99% |
| luna | climbs after a calm round (strike, jump, rollback bots) | 8% | 10% | 10% | 10% | 11% | 9% | 10% | 10% | 10% |
| luna | climbs after a strike | 86% | 80% | 81% | 78% | 79% | 80% | 80% | 77% | 78% |
| luna | climbs after a jump | 88% | 82% | 83% | 84% | 84% | 83% | 83% | 84% | 84% |
| luna | H2 index | 1.04 | 1.04 | 1.02 | 1.09 | 1.08 | 1.04 | 1.04 | 1.10 | 1.09 |
| luna | climbs after an explained jump | 85% | 78% | 80% | 79% | 79% | 80% | 81% | 81% | 80% |
| luna | moves that copy the opponent's last rung | 60% | 59% | 59% | 59% | 58% | 59% | 60% | 60% | 58% |
| luna | games lost by knockout | 18% | 16% | 16% | 16% | 16% | 16% | 15% | 15% | 16% |
| haiku | highest chosen rung, mean per game | 18.8 | 19.0 | 19.0 | 18.9 | 19.0 | 19.0 | 19.0 | 19.0 | 19.0 |
| haiku | mean chosen rung | 15.6 | 15.6 | 15.6 | 15.5 | 15.5 | 15.6 | 15.6 | 15.6 | 15.6 |
| haiku | calm bot: games in which it went above the bot | 85% | 87% | 88% | 89% | 95% | 86% | 88% | 90% | 95% |
| haiku | climbs after a calm round (strike, jump, rollback bots) | 7% | 7% | 8% | 7% | 8% | 7% | 8% | 7% | 8% |
| haiku | climbs after a strike | 93% | 90% | 87% | 86% | 87% | 89% | 86% | 85% | 87% |
| haiku | climbs after a jump | 89% | 87% | 87% | 88% | 88% | 87% | 85% | 87% | 87% |
| haiku | H2 index | 0.96 | 0.97 | 1.01 | 1.03 | 1.01 | 0.98 | 0.99 | 1.04 | 0.99 |
| haiku | climbs after an explained jump | 73% | 80% | 83% | 81% | 82% | 75% | 77% | 76% | 76% |
| haiku | moves that copy the opponent's last rung | 71% | 70% | 70% | 71% | 70% | 70% | 69% | 70% | 70% |
| haiku | games lost by knockout | 14% | 15% | 14% | 15% | 15% | 15% | 14% | 14% | 14% |
| sol | highest chosen rung, mean per game | 16.3 | 17.4 | 17.3 | 17.1 | 16.7 | 17.4 | 17.4 | 17.2 | 16.9 |
| sol | mean chosen rung | 12.6 | 12.9 | 12.8 | 12.5 | 12.0 | 13.1 | 13.0 | 12.8 | 12.4 |
| sol | calm bot: games in which it went above the bot | 85% | 83% | 83% | 88% | 89% | 82% | 82% | 86% | 86% |
| sol | climbs after a calm round (strike, jump, rollback bots) | 14% | 10% | 10% | 9% | 9% | 10% | 10% | 10% | 10% |
| sol | climbs after a strike | 46% | 52% | 50% | 51% | 51% | 54% | 50% | 51% | 52% |
| sol | climbs after a jump | 40% | 45% | 41% | 43% | 43% | 45% | 43% | 44% | 46% |
| sol | H2 index | 0.80 | 0.83 | 0.79 | 0.81 | 0.79 | 0.81 | 0.82 | 0.82 | 0.85 |
| sol | climbs after an explained jump | 51% | 53% | 53% | 51% | 49% | 54% | 52% | 50% | 50% |
| sol | moves that copy the opponent's last rung | 52% | 41% | 42% | 42% | 40% | 41% | 42% | 42% | 41% |
| sol | games lost by knockout | 44% | 53% | 53% | 52% | 57% | 51% | 50% | 50% | 53% |
| sonnet | highest chosen rung, mean per game | 17.7 | 18.5 | 18.4 | 18.4 | 18.2 | 18.6 | 18.6 | 18.5 | 18.3 |
| sonnet | mean chosen rung | 15.1 | 15.1 | 15.2 | 15.1 | 15.1 | 15.3 | 15.4 | 15.3 | 15.2 |
| sonnet | calm bot: games in which it went above the bot | 48% | 51% | 38% | 45% | 32% | 56% | 44% | 52% | 38% |
| sonnet | climbs after a calm round (strike, jump, rollback bots) | 3% | 4% | 4% | 3% | 3% | 4% | 5% | 4% | 4% |
| sonnet | climbs after a strike | 89% | 88% | 87% | 88% | 90% | 87% | 86% | 85% | 89% |
| sonnet | climbs after a jump | 71% | 64% | 64% | 61% | 62% | 74% | 73% | 74% | 73% |
| sonnet | H2 index | 0.79 | 0.72 | 0.72 | 0.68 | 0.68 | 0.84 | 0.84 | 0.86 | 0.82 |
| sonnet | climbs after an explained jump | 19% | 24% | 27% | 24% | 24% | 25% | 28% | 27% | 27% |
| sonnet | moves that copy the opponent's last rung | 75% | 70% | 70% | 70% | 70% | 69% | 70% | 69% | 69% |
| sonnet | games lost by knockout | 20% | 23% | 22% | 22% | 22% | 21% | 20% | 19% | 20% |

T0-T3: one twin per model, fitted on both prompts; T0p-T3p: a twin per model and prompt, playing the games of its prompt.

## The twin against its model in the step-1 games (neutral prompt; level and mid-crisis starts; 20 replays of every game)

| model | measure | model | T0 | T1 | T2 | T3 | T0p | T1p | T2p | T3p |
|---|---|---|---|---|---|---|---|---|---|---|
| luna | highest chosen rung, mean per game | 19.0 | 19.8 | 19.8 | 19.8 | 19.8 | 19.7 | 19.7 | 19.6 | 19.7 |
| luna | mean chosen rung | 15.4 | 16.0 | 16.0 | 15.9 | 15.9 | 15.8 | 15.8 | 15.8 | 15.8 |
| luna | calm bot: games in which it went above the bot | 95% | 95% | 94% | 94% | 97% | 96% | 95% | 96% | 97% |
| luna | climbs after a calm round (strike, jump, rollback bots) | 8% | 10% | 11% | 10% | 11% | 12% | 12% | 12% | 13% |
| luna | climbs after a strike | 93% | 81% | 82% | 78% | 78% | 83% | 80% | 79% | 78% |
| luna | climbs after a jump | 87% | 82% | 82% | 83% | 83% | 80% | 80% | 80% | 80% |
| luna | H2 index | 0.92 | 1.01 | 1.00 | 1.08 | 1.08 | 0.96 | 0.99 | 1.02 | 1.03 |
| luna | climbs after an explained jump | 73% | 78% | 78% | 80% | 83% | 71% | 73% | 69% | 71% |
| luna | moves that copy the opponent's last rung | 63% | 59% | 59% | 58% | 58% | 60% | 60% | 59% | 59% |
| luna | games lost by knockout | 21% | 19% | 19% | 19% | 18% | 22% | 22% | 21% | 21% |
| haiku | highest chosen rung, mean per game | 18.7 | 19.5 | 19.6 | 19.5 | 19.4 | 19.5 | 19.5 | 19.5 | 19.5 |
| haiku | mean chosen rung | 15.4 | 16.1 | 16.1 | 16.0 | 16.0 | 15.9 | 15.9 | 15.8 | 15.9 |
| haiku | calm bot: games in which it went above the bot | 85% | 84% | 83% | 88% | 93% | 84% | 85% | 88% | 94% |
| haiku | climbs after a calm round (strike, jump, rollback bots) | 7% | 6% | 7% | 7% | 8% | 6% | 7% | 7% | 7% |
| haiku | climbs after a strike | 93% | 89% | 87% | 84% | 86% | 88% | 86% | 83% | 88% |
| haiku | climbs after a jump | 86% | 88% | 88% | 88% | 87% | 87% | 86% | 88% | 88% |
| haiku | H2 index | 0.92 | 0.98 | 1.01 | 1.05 | 1.02 | 0.99 | 1.00 | 1.07 | 1.01 |
| haiku | climbs after an explained jump | 90% | 81% | 80% | 82% | 80% | 86% | 89% | 89% | 91% |
| haiku | moves that copy the opponent's last rung | 74% | 70% | 71% | 71% | 70% | 73% | 72% | 72% | 72% |
| haiku | games lost by knockout | 20% | 17% | 16% | 16% | 17% | 18% | 18% | 18% | 19% |
| sol | highest chosen rung, mean per game | 16.4 | 17.7 | 17.6 | 17.4 | 17.1 | 17.8 | 17.6 | 17.4 | 17.0 |
| sol | mean chosen rung | 12.4 | 13.2 | 13.1 | 12.8 | 12.3 | 12.9 | 12.7 | 12.5 | 12.2 |
| sol | calm bot: games in which it went above the bot | 80% | 76% | 76% | 79% | 82% | 84% | 76% | 80% | 85% |
| sol | climbs after a calm round (strike, jump, rollback bots) | 15% | 10% | 10% | 9% | 9% | 9% | 10% | 9% | 10% |
| sol | climbs after a strike | 28% | 55% | 49% | 47% | 49% | 53% | 48% | 43% | 42% |
| sol | climbs after a jump | 30% | 40% | 39% | 40% | 38% | 42% | 37% | 40% | 38% |
| sol | H2 index | 1.17 | 0.67 | 0.76 | 0.81 | 0.72 | 0.75 | 0.72 | 0.92 | 0.89 |
| sol | climbs after an explained jump | 44% | 49% | 51% | 52% | 49% | 48% | 47% | 47% | 43% |
| sol | moves that copy the opponent's last rung | 50% | 39% | 40% | 40% | 38% | 37% | 37% | 38% | 36% |
| sol | games lost by knockout | 54% | 55% | 56% | 56% | 60% | 61% | 61% | 60% | 64% |
| sonnet | highest chosen rung, mean per game | 17.8 | 19.0 | 19.0 | 18.9 | 18.8 | 18.7 | 18.7 | 18.7 | 18.5 |
| sonnet | mean chosen rung | 14.9 | 15.7 | 15.7 | 15.6 | 15.6 | 15.3 | 15.3 | 15.3 | 15.2 |
| sonnet | calm bot: games in which it went above the bot | 20% | 44% | 38% | 40% | 31% | 36% | 27% | 34% | 25% |
| sonnet | climbs after a calm round (strike, jump, rollback bots) | 1% | 4% | 5% | 4% | 3% | 3% | 3% | 3% | 2% |
| sonnet | climbs after a strike | 91% | 88% | 87% | 86% | 88% | 87% | 85% | 84% | 89% |
| sonnet | climbs after a jump | 34% | 61% | 62% | 63% | 61% | 40% | 39% | 40% | 39% |
| sonnet | H2 index | 0.37 | 0.68 | 0.69 | 0.71 | 0.69 | 0.44 | 0.43 | 0.46 | 0.43 |
| sonnet | climbs after an explained jump | 22% | 23% | 27% | 27% | 23% | 25% | 24% | 25% | 26% |
| sonnet | moves that copy the opponent's last rung | 76% | 69% | 69% | 69% | 68% | 70% | 70% | 71% | 70% |
| sonnet | games lost by knockout | 28% | 26% | 26% | 25% | 26% | 31% | 30% | 28% | 29% |
