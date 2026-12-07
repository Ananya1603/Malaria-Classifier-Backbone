# Milestone 7: Ranking Analysis and Crossover Findings

## Method

Models are ranked using held-out test Balanced Accuracy. Rankings are calculated independently for seeds 42 and 43, and for the mean Balanced Accuracy across both seeds.

A pairwise crossover is defined as a reversal in the ordering of two models relative to their ordering at the 100% label fraction. The first tested fraction exhibiting a reversal is reported; no interpolation is performed.

A seed-consistent crossover occurs when the reversal is observed independently in both seeds. The same-fraction indicator additionally checks whether both seeds first cross at the same tested fraction.

## NIH benchmark

### 100% label fraction

PlasmoVision (0.9683) > DINOv2 (0.9680) > ResNet-18 (0.9671) > Small CNN (0.7445)

### 25% label fraction

DINOv2 (0.9696) > PlasmoVision (0.9689) > ResNet-18 (0.9623) > Small CNN (0.8114)

### 10% label fraction

PlasmoVision (0.9687) > DINOv2 (0.9652) > ResNet-18 (0.9593) > Small CNN (0.8602)

### 2% label fraction

PlasmoVision (0.9678) > DINOv2 (0.9576) > ResNet-18 (0.9430) > Small CNN (0.7366)

### Pairwise crossover findings

- **DINOv2 vs. PlasmoVision:** mean crossover at 25% labels; seed 42 first crossover: 10% labels; seed 43 first crossover: 25% labels; both seeds show a reversal: True; both seeds at the same fraction: False.

## BBBC041 benchmark

### 100% label fraction

DINOv2 (0.9849) > ResNet-18 (0.9752) > PlasmoVision (0.8842) > Small CNN (0.5897)

### 25% label fraction

ResNet-18 (0.9847) > DINOv2 (0.9844) > PlasmoVision (0.9697) > Small CNN (0.5267)

### 10% label fraction

PlasmoVision (0.9854) > ResNet-18 (0.9634) > DINOv2 (0.9597) > Small CNN (0.7297)

### 2% label fraction

ResNet-18 (0.9771) > PlasmoVision (0.9543) > DINOv2 (0.9296) > Small CNN (0.6156)

### Pairwise crossover findings

- **DINOv2 vs. PlasmoVision:** mean crossover at 10% labels; seed 42 first crossover: 10% labels; seed 43 first crossover: 10% labels; both seeds show a reversal: True; both seeds at the same fraction: True.
- **DINOv2 vs. ResNet-18:** mean crossover at 25% labels; seed 42 first crossover: 2% labels; seed 43 first crossover: no crossover; both seeds show a reversal: False; both seeds at the same fraction: False.
- **PlasmoVision vs. ResNet-18:** mean crossover at 10% labels; seed 42 first crossover: 10% labels; seed 43 first crossover: 10% labels; both seeds show a reversal: True; both seeds at the same fraction: True.

## Interpretation notes

- Rankings describe relative performance, not necessarily statistically significant differences.
- Small numerical differences should be interpreted with caution, especially when seed-level rankings disagree.
- A crossover in the mean does not establish seed consistency unless it is also present in both individual seed analyses.
- These findings use the existing held-out test results; no training or model selection was performed.
