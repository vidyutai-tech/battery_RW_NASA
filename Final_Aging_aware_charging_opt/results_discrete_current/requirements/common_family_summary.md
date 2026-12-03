# Families every cell shares, by energy target and time limit

Currents are restricted to 1.0, 1.5, 2.0, 3.0, 4.5 A. A family is shared when every cell has a feasible GP-BO trial whose current actually
follows that family (a two-step or three-step counts only if its last step is reached).
Reward is the advantage over CCCV 1.0 A with the same energy target and no time limit.

## 30% in 20 min

Shared families: CCCV, Two-step.

| Family | RW9 | RW10 | RW11 | RW12 |
|---|---|---|---|---|
| CCCV | CCCV, 3.0/2.0 A, R=472 | CCCV, 4.5/3.0/2.0 A, R=487 | CCCV, 4.5/3.0 A, R=691 | CCCV, 4.5/2.0 A, R=420 |
| Two-step | Two-step, 3.0/2.0/1.5 A, R=465 | Two-step, 4.5/3.0/2.0/1.5 A, R=482 | Two-step, 3.0/2.0 A, R=678 | Two-step, 2.0/1.5 A, R=399 |

## 40% in 30 min

Shared families: CCCV, Two-step, Three-step.

| Family | RW9 | RW10 | RW11 | RW12 |
|---|---|---|---|---|
| CCCV | CCCV, 2.0/1.5 A, R=443 | CCCV, 2.0 A, R=525 | CCCV, 3.0 A, R=775 | CCCV, 4.5/2.0 A, R=461 |
| Two-step | Two-step, 3.0/2.0/1.5/1.0 A, R=414 | Two-step, 2.0/1.5 A, R=519 | Two-step, 3.0/2.0 A, R=773 | Two-step, 2.0/1.5 A, R=436 |
| Three-step | Three-step, 2.0/1.5/1.0 A, R=402 | Three-step, 2.0/1.5/1.0 A, R=420 | Three-step, 3.0/2.0/1.5 A, R=675 | Three-step, 2.0/1.5/1.0 A, R=340 |

## 50% in 30 min

Shared families: none.

## 60% in 45 min

Shared families: CCCV, Two-step.

| Family | RW9 | RW10 | RW11 | RW12 |
|---|---|---|---|---|
| CCCV | CCCV, 2.0/1.5/1.0 A, R=306 | CCCV, 2.0 A, R=606 | CCCV, 2.0 A, R=748 | CCCV, 4.5/2.0 A, R=563 |
| Two-step | Two-step, 3.0/2.0/1.5 A, R=363 | Two-step, 2.0/1.5 A, R=597 | Two-step, 2.0/1.5 A, R=733 | Two-step, 2.0/1.5 A, R=535 |

