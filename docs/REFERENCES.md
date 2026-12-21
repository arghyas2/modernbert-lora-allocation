# References

Verified against the primary arXiv abstract pages and official model configuration on 2026-12-20.

1. Benjamin Warner et al. (2024). **Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference.** arXiv:2412.13663. https://arxiv.org/abs/2412.13663
   ModernBERT architecture and efficiency motivation. Official checkpoint: https://huggingface.co/answerdotai/ModernBERT-base ; configuration: https://huggingface.co/answerdotai/ModernBERT-base/blob/main/config.json
2. Edward J. Hu et al. (2021). **LoRA: Low-Rank Adaptation of Large Language Models.** arXiv:2106.09685 (ICLR 2022). https://arxiv.org/abs/2106.09685
   Standard low-rank additive updates and zero-B initialization.
3. Qingru Zhang et al. (2023). **AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning.** arXiv:2303.10512. https://arxiv.org/abs/2303.10512
   Related rank-allocation research. This project compares fixed depth allocations and does not implement adaptive SVD allocation.
4. AG News dataset distribution: https://huggingface.co/datasets/fancyzhx/ag_news
   Cite the exact dataset revision from the generated manifest. Original character-level text classification dataset paper: Xiang Zhang, Junbo Zhao, and Yann LeCun (2015), *Character-level Convolutional Networks for Text Classification*, https://arxiv.org/abs/1509.01626 .
5. Pinned ModernBERT implementation: https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/modernbert/modeling_modernbert.py

Keep exact model/data revisions and the resolved HPC package list with the report's reproducibility artifacts.
