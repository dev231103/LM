import numpy as np
from hmmlearn.hmm import GaussianHMM
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Define HMM parameters
hidden_states = 2
n_samples = 1000

# Transition probabilities
trans_probs = np.array([[0.7, 0.3],
                        [0.4, 0.6]])

# Means and covariances for each hidden state
means = np.array([[0.0], [5.0]])
covars = np.array([[[1.0]], [[1.0]]])  # Correct shape for 'full' covariance type

# Initialize and define model parameters
model = GaussianHMM(
    n_components=hidden_states,
    covariance_type="full",
    n_iter=1000,
    init_params=""  # <- prevents reinitialization
)

model.startprob_ = np.array([0.6, 0.4])
model.transmat_ = trans_probs
model.means_ = means
model.covars_ = covars

# Generate synthetic data (X = observations, Z = true hidden states)
X, Z = model.sample(n_samples)

# Fit model to the observations
model.fit(X)

# Predict hidden states based on fitted model
predicted_states = model.predict(X)

# --- Visualization ---
plt.figure(figsize=(12, 6))
plt.plot(X, label='Observations')
plt.plot(predicted_states, label='Predicted Hidden States', linestyle='--')
plt.legend()
plt.title('Hidden Markov Model (HMM) - Predicted Hidden States')
plt.xlabel('Time Step')
plt.ylabel('Observation Value')
plt.show()
