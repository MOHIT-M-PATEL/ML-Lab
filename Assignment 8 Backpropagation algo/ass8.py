import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score

# --- 1. Activation Functions and their Derivatives ---

def sigmoid(x):
    """Sigmoid activation function"""
    # Clip values to avoid overflow in exp(-x)
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Derivative of the sigmoid function"""
    s = sigmoid(x)
    return s * (1 - s)

def softmax(x):
    """Softmax activation function for multi-class classification"""
    # Subtract max for numerical stability (prevents overflow)
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

# --- 2. Neural Network Class ---

class NeuralNetwork:
    """
    A simple feedforward neural network with one hidden layer,
    trained using backpropagation.
    
    Architecture:
    Input Layer -> Hidden Layer (sigmoid) -> Output Layer (softmax)
    
    Loss Function:
    Categorical Cross-Entropy
    """
    def __init__(self, input_size, hidden_size, output_size):
        # Initialize architecture
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Initialize weights and biases
        # Using small random numbers to break symmetry
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * 0.01
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * 0.01
        self.b2 = np.zeros((1, self.output_size))

    def _compute_loss(self, y_true_one_hot, y_pred_proba):
        """
        Computes the categorical cross-entropy loss.
        
        Parameters:
        y_true_one_hot (np.array): Ground truth labels, one-hot encoded (n_samples, output_size)
        y_pred_proba (np.array): Predicted probabilities from softmax (n_samples, output_size)
        
        Returns:
        float: The average loss over the batch.
        """
        n_samples = y_true_one_hot.shape[0]
        # Clip probabilities to avoid log(0)
        y_pred_proba_clipped = np.clip(y_pred_proba, 1e-12, 1. - 1e-12)
        
        # Calculate loss
        loss = -np.sum(y_true_one_hot * np.log(y_pred_proba_clipped)) / n_samples
        return loss

    def _forward(self, X):
        """
        Performs the forward pass.
        
        X (np.array): Input data (n_samples, input_size)
        
        Returns:
        cache (dict): A dictionary storing intermediate values needed for backprop.
        a2 (np.array): The final output (probabilities) from the softmax (n_samples, output_size)
        """
        # Layer 1 (Hidden Layer)
        # z1 = X.W1 + b1
        z1 = np.dot(X, self.W1) + self.b1
        # a1 = sigmoid(z1)
        a1 = sigmoid(z1)
        
        # Layer 2 (Output Layer)
        # z2 = a1.W2 + b2
        z2 = np.dot(a1, self.W2) + self.b2
        # a2 = softmax(z2)
        a2 = softmax(z2)
        
        # Store intermediate values in a cache for use in backpropagation
        cache = {
            "z1": z1, # Linear output of hidden layer
            "a1": a1, # Activation of hidden layer
            "z2": z2, # Linear output of output layer
            "a2": a2  # Activation of output layer (final probabilities)
        }
        return cache, a2

    def _backward(self, X, y_true_one_hot, cache):
        """
        Performs the backpropagation step.
        
        X (np.array): Input data (n_samples, input_size)
        y_true_one_hot (np.array): Ground truth labels, one-hot encoded (n_samples, output_size)
        cache (dict): Intermediate values from the forward pass.
        
        Returns:
        grads (dict): A dictionary containing the gradients for all parameters.
        """
        n_samples = X.shape[0]
        
        # Retrieve values from cache
        z1 = cache["z1"]
        a1 = cache["a1"]
        # z2 = cache["z2"] # Not explicitly needed for gradient calculation
        a2 = cache["a2"] # These are the predicted probabilities
        
        # --- 1. Compute Gradient at Output Layer ---
        # The derivative of Cross-Entropy Loss w.r.t. the linear output (z2)
        # when using a Softmax activation is simply: (a2 - y_true_one_hot)
        # This is a very convenient simplification.
        # d_L/d_z2
        d_z2 = (a2 - y_true_one_hot) / n_samples
        
        # Gradient for W2 (Output Weights)
        # d_L/d_W2 = d_L/d_z2 * d_z2/d_W2 = d_z2 * a1.T
        d_W2 = np.dot(a1.T, d_z2)
        
        # Gradient for b2 (Output Bias)
        # d_L/d_b2 = d_L/d_z2 * d_z2/d_b2 = d_z2 * 1
        d_b2 = np.sum(d_z2, axis=0, keepdims=True)
        
        # --- 2. Propagate Error to Hidden Layer ---
        # Gradient w.r.t. hidden layer activation (a1)
        # d_L/d_a1 = d_L/d_z2 * d_z2/d_a1 = d_z2 * W2.T
        d_a1 = np.dot(d_z2, self.W2.T)
        
        # Gradient w.r.t. hidden layer linear output (z1)
        # d_L/d_z1 = d_L/d_a1 * d_a1/d_z1 = d_a1 * sigmoid_derivative(z1)
        d_z1 = d_a1 * sigmoid_derivative(z1)
        
        # --- 3. Compute Gradient at Hidden Layer ---
        # Gradient for W1 (Hidden Weights)
        # d_L/d_W1 = d_L/d_z1 * d_z1/d_W1 = d_z1 * X.T
        d_W1 = np.dot(X.T, d_z1)
        
        # Gradient for b1 (Hidden Bias)
        # d_L/d_b1 = d_L/d_z1 * d_z1/d_b1 = d_z1 * 1
        d_b1 = np.sum(d_z1, axis=0, keepdims=True)
        
        grads = {
            "d_W1": d_W1,
            "d_b1": d_b1,
            "d_W2": d_W2,
            "d_b2": d_b2
        }
        return grads

    def _update_params(self, grads, learning_rate):
        """
        Updates the model's parameters using gradient descent.
        """
        self.W1 -= learning_rate * grads["d_W1"]
        self.b1 -= learning_rate * grads["d_b1"]
        self.W2 -= learning_rate * grads["d_W2"]
        self.b2 -= learning_rate * grads["d_b2"]

    def fit(self, X_train, y_train, epochs, learning_rate, print_loss_every=100):
        """
        Trains the neural network using backpropagation.
        
        X_train (np.array): Training data (n_samples, input_size)
        y_train (np.array): Training labels (n_samples,) - NOT one-hot
        epochs (int): Number of passes over the entire dataset
        learning_rate (float): Step size for gradient descent
        """
        
        # We need y_train to be one-hot encoded for the loss and backprop
        # Reshape y_train to be 2D array (n_samples, 1)
        y_train_reshaped = y_train.reshape(-1, 1)
        # Initialize and fit the one-hot encoder
        encoder = OneHotEncoder(sparse_output=False, categories='auto')
        y_train_one_hot = encoder.fit_transform(y_train_reshaped)
        
        print("Starting training...")
        for epoch in range(epochs):
            # 1. Forward Pass
            cache, y_pred_proba = self._forward(X_train)
            
            # 2. Compute Loss
            loss = self._compute_loss(y_train_one_hot, y_pred_proba)
            
            # 3. Backward Pass (Backpropagation)
            grads = self._backward(X_train, y_train_one_hot, cache)
            
            # 4. Update Parameters (Gradient Descent)
            self._update_params(grads, learning_rate)
            
            # 5. Print Loss periodically
            if (epoch % print_loss_every == 0) or (epoch == epochs - 1):
                print(f"Epoch {epoch}/{epochs} --- Loss: {loss:.4f}")
        
        print("Training complete.")

    def predict(self, X):
        """
        Makes predictions on new data.
        
        X (np.array): Data to predict on (n_samples, input_size)
        
        Returns:
        np.array: Predicted class labels (e.g., 0, 1, or 2)
        """
        # Perform a forward pass to get probabilities
        _cache, y_pred_proba = self._forward(X)
        
        # Return the class index with the highest probability
        return np.argmax(y_pred_proba, axis=1)

# --- Example Usage ---

if __name__ == "__main__":
    
    # 1. Load and prepare the Iris dataset
    print("Loading Iris dataset...")
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # 2. Preprocess the data
    # Scale features for better convergence
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # 4. Initialize the Neural Network
    # Input size = 4 features
    # Hidden size = 10 neurons (arbitrary choice)
    # Output size = 3 classes
    input_size = X_train.shape[1]
    hidden_size = 10
    output_size = len(np.unique(y))
    
    nn = NeuralNetwork(
        input_size=input_size, 
        hidden_size=hidden_size, 
        output_size=output_size
    )
    
    # 5. Train the network
    nn.fit(
        X_train, 
        y_train, 
        epochs=2000, 
        learning_rate=0.1, 
        print_loss_every=200 # <-- This was the line with the typo
    )
    
    # 6. Test the network
    print("\n--- Testing Phase ---")
    y_pred = nn.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test set: {accuracy * 100:.2f}%")

