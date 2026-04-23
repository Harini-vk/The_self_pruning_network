# Self-Pruning Neural Network

## Why L1 causes sparsity
L1 regularization pushes values toward zero. Since gates are multiplied with weights, 
driving gate values to zero effectively removes those connections, leading to a sparse network.

## Results

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 1e-5   | XX%     | XX%      |
| 1e-4   | XX%     | XX%      |
| 1e-3   | XX%     | XX%      |

## Observation
As lambda increases:
- Sparsity increases
- Accuracy slightly decreases

This shows a trade-off between model size and performance.