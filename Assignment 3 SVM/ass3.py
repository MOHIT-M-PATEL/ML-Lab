import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class SupportVectorMachine:
    """
    A simple implementation of a linear Support Vector Machine (SVM)
    for binary classification, trained using gradient descent.

    This implementation uses the Hinge Loss and L2 regularization.
    The optimization goal is to minimize:
    L = (1/n) * Σ[max(0, 1 - y_i * (w · x_i + b))] + λ * ||w||²
    
    Here, λ (lambda) is the regularization parameter.
    """

    def __init__(self, learning_rate=0.001, reg_param=0.01, n_iters=1000):
        """
        Initializes the SVM classifier.

        Args:
            learning_rate (float): The step size for gradient descent.
            reg_param (float): The regularization parameter (lambda).
            n_iters (int): The number of iterations for gradient descent.
        """
        self.lr = learning_rate
        self.lambda_param = reg_param
        self.n_iters = n_iters
        self.w = None  # Weights
        self.b = None  # Bias
        self._classes = None # To store original class labels

    def fit(self, X, y):
        """
        Trains the SVM classifier using the input data (X) and labels (y).

        Args:
            X (np.array): Training data of shape (n_samples, n_features).
            y (np.array): Target labels of shape (n_samples,).
                          Assumes binary classification (e.g., 0 and 1).
        """
        n_samples, n_features = X.shape

        # Store the unique class labels (e.g., 0 and 1)
        self._classes = np.unique(y)
        if len(self._classes) != 2:
            raise ValueError("SVM is a binary classifier. Please provide data with 2 classes.")

        # Convert labels to -1 and 1 for SVM hinge loss calculation
        # Assign -1 to the first class, 1 to the second class
        y_ = np.where(y == self._classes[0], -1, 1)

        # Initialize weights and bias to zeros
        self.w = np.zeros(n_features)
        self.b = 0

        # Gradient Descent optimization
        for _ in range(self.n_iters):
            dw = np.zeros(n_features)
            db = 0
            
            # Loop over all samples (Batch Gradient Descent)
            for idx, x_i in enumerate(X):
                y_i = y_[idx]
                
                # Condition for hinge loss: y_i * (w · x_i + b) >= 1
                condition = y_i * (np.dot(x_i, self.w) + self.b)
                
                if condition < 1:
                    # Sample is misclassified or within the margin
                    # Gradient of hinge loss part: -y_i * x_i
                    dw += -y_i * x_i
                    # Gradient of hinge loss part: -y_i
                    db += -y_i
            
            # Get average gradient across all samples
            dw /= n_samples
            db /= n_samples

            # Add gradient of regularization term: 2 * λ * w
            dw += 2 * self.lambda_param * self.w

            # Update weights and bias
            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        """
        Predicts class labels for new data (X).

        Args:
            X (np.array): Data to predict on, shape (n_samples, n_features).

        Returns:
            np.array: Predicted class labels (original format, e.g., 0 or 1).
        """
        if self.w is None or self.b is None:
            raise RuntimeError("Classifier has not been trained. Call fit() first.")
            
        # Calculate the linear output (decision function)
        linear_output = np.dot(X, self.w) + self.b
        
        # Get the sign of the output (-1 or 1)
        # We use <= 0 for -1 to handle the 0-case consistently
        signed_preds = np.where(linear_output <= 0, -1, 1)

        # Map predictions from -1, 1 back to the original class labels
        final_preds = np.where(signed_preds == -1, self._classes[0], self._classes[1])
        
        return final_preds

# --- Example Usage ---

def plot_decision_boundary(X, y, model):
    """
    Helper function to visualize the decision boundary and margins of the SVM.
    Only works for 2D feature data.
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=50, edgecolors='k', alpha=0.8)
    
    ax = plt.gca()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    # Create a grid to evaluate the model
    xx = np.linspace(xlim[0], xlim[1], 50)
    yy = np.linspace(ylim[0], ylim[1], 50)
    YY, XX = np.meshgrid(yy, xx)
    xy = np.vstack([XX.ravel(), YY.ravel()]).T
    
    # Get model parameters
    w = model.w
    b = model.b
    
    if w is None or b is None:
        plt.title("Model not trained")
        plt.show()
        return
        
    # Check if weights are valid for plotting
    if w[1] == 0:
        print("Cannot plot decision boundary (vertical line).")
        return

    # Calculate hyperplane values
    # Decision boundary: w.x + b = 0  =>  w0*x0 + w1*x1 + b = 0  =>  x1 = (-w0*x0 - b) / w1
    x1_db = (-w[0] * xx - b) / w[1]
    
    # Positive margin: w.x + b = 1
    x1_pos_margin = (-w[0] * xx - b + 1) / w[1]
    
    # Negative margin: w.x + b = -1
    x1_neg_margin = (-w[0] * xx - b - 1) / w[1]
    
    # Plot the hyperplanes
    plt.plot(xx, x1_db, 'k-', lw=2, label='Decision Boundary')
    plt.plot(xx, x1_pos_margin, 'k--', lw=1, label='Positive Margin')
    plt.plot(xx, x1_neg_margin, 'k--', lw=1, label='Negative Margin')
    
    plt.fill_between(xx, x1_db, x1_pos_margin, color='gray', alpha=0.1)
    plt.fill_between(xx, x1_db, x1_neg_margin, color='gray', alpha=0.1)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('SVM Decision Boundary and Margins (from Scratch)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.show()

if __name__ == "__main__":
    
    # 1. Generate synthetic data
    # We create linearly separable data for this linear SVM
    X, y = make_blobs(
        n_samples=100, 
        n_features=2, 
        centers=2, 
        cluster_std=1.2, 
        random_state=42
    )

    # 2. Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=123
    )

    # 3. Initialize and train the SVM
    print("Training the SVM classifier...")
    # Adjust learning_rate and reg_param as needed
    svm = SupportVectorMachine(learning_rate=0.01, reg_param=0.001, n_iters=1000)
    svm.fit(X_train, y_train)
    print("Training complete.")

    # 4. Make predictions
    y_pred = svm.predict(X_test)

    # 5. Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test set: {accuracy * 100:.2f}%")

    # 6. Visualize the result (using the training data for a clearer plot)
    try:
        plot_decision_boundary(X_train, y_train, svm)
    except Exception as e:
        print(f"Could not plot boundary: {e}")
