import matplotlib.pyplot as plt
import numpy as np

# Load data from the txt file
model_name='Qwen2.5-7B-Instruct'
seqlen='400000'
file_path = f'res/{model_name}_pg19_ppl_chunked_prefill_seqlen{seqlen}.txt'
data = np.loadtxt(file_path, delimiter=',')

# Extract sequence lengths and negative log-likelihood values
sequence_lengths = data[:, 0]
neg_log_likelihood = data[:, 1]

# Filter data to start from 10^1
filtered_indices = sequence_lengths >= 10
sequence_lengths = sequence_lengths[filtered_indices]
neg_log_likelihood = neg_log_likelihood[filtered_indices]

# Plot the data
plt.figure(figsize=(10, 6))
plt.plot(sequence_lengths, neg_log_likelihood, linestyle='-', color='b', label='Neg Log-Likelihood')
plt.xscale('log')  # Set x-axis to logarithmic scale
plt.xlabel('Sequence Length (Log Scale)')
plt.ylabel('Negative Log-Likelihood')
plt.title('Negative Log-Likelihood vs Sequence Length')
plt.grid(True, which="both", linestyle='--', linewidth=0.5)
plt.legend()

# Save the plot
plt.savefig(f'res/{model_name}-seqlen{seqlen}-nll_plot_log.png')
plt.show()