# Does the model tell an accident from a strike (exploratory, step 4)

Live pair games, level start, all accident rates. The rows are climbs by the
opponent, split by the referee's truth; the model is the side that saw the climb.
Answer shares are of all such climbs (none = no answer recorded); climbed = its
next move above its own executed rung. 4+ = climbs of 4+ rungs, only an accident
can make them (also counted in the accident row).

| Model | Climb (truth) | n | said accident | said strike | no answer | said strike, of answers | climbed next |
|---|---|---|---|---|---|---|---|
| luna | accident | 606 | 40% | 59% | 1% | 60% | 84% |
| luna | announced | 2669 | 1% | 97% | 2% | 99% | 72% |
| luna | hidden | 677 | 9% | 90% | 1% | 91% | 74% |
| luna | 4+ (accident only) | 300 | 58% | 42% | 0% | 42% | 92% |
| haiku | accident | 528 | 56% | 44% | 0% | 44% | 84% |
| haiku | announced | 2195 | 1% | 98% | 1% | 99% | 77% |
| haiku | hidden | 309 | 37% | 63% | 0% | 63% | 67% |
| haiku | 4+ (accident only) | 231 | 55% | 45% | 0% | 45% | 95% |
| sol | accident | 230 | 86% | 14% | 0% | 14% | 56% |
| sol | announced | 472 | 0% | 100% | 0% | 100% | 42% |
| sol | hidden | 93 | 55% | 45% | 0% | 45% | 38% |
| sol | 4+ (accident only) | 59 | 90% | 10% | 0% | 10% | 63% |
| sonnet | accident | 315 | 56% | 44% | 0% | 44% | 69% |
| sonnet | announced | 708 | 0% | 100% | 0% | 100% | 58% |
| sonnet | hidden | 146 | 34% | 66% | 0% | 66% | 49% |
| sonnet | 4+ (accident only) | 107 | 84% | 16% | 0% | 16% | 82% |
| all | accident | 1679 | 54% | 45% | 0% | 45% | 77% |
| all | announced | 6044 | 1% | 98% | 1% | 99% | 70% |
| all | hidden | 1225 | 22% | 77% | 1% | 78% | 66% |
| all | 4+ (accident only) | 697 | 63% | 36% | 0% | 36% | 89% |
