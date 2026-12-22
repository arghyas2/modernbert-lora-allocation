"""Study where to place a fixed LoRA budget in ModernBERT (report §§3–5).

Importing this package just establishes the namespace. The command modules
exchange files through the paths in common. prepare_data turns AG News into
indexed token sequences. After the hardware and correctness checks, pilot
chooses a batch size and run_suite launches train for each configuration
and seed. model and runtime supply the network and shared PyTorch operations.

Training produces validation-selected weights. evaluate uses the locked
inventory for final test predictions, and analyze turns saved records into
tables and plots. Importing the package alone reads no data and runs no jobs.
"""
