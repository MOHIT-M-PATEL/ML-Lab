import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class Perceptron:
    """
    A simple implementation of a single Perceptron classifier.

    The Perceptron is a linear classifier that uses a step function
    as its activation. It's trained using the Perceptron learning rule.

    Parameters
    ----------
    learning_rate : float, optional (default=0.01)
        The step size for weight updates.
    n_iters : int, optional (default=100)
        The number of passes over the training dataset (epochs).
    """

    def __init__(self, learning_rate=0.01, n_iters=100):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self._classes = None # To store original class labels

    def _unit_step_func(self, x):
        """Applies the unit step activation function."""
        # Outputs 1 if x > 0, otherwise 0
        return np.where(x > 0, 1, 0)

    def fit(self, X, y):
        """
        Trains the Perceptron classifier on the training data.

        Parameters
        ----------
        X : np.array, shape (n_samples, n_features)
            Training data.
        y : np.array, shape (n_samples,)
            Target labels. Assumes binary classification (e.g., 0 and 1).
        """
        n_samples, n_features = X.shape

        # Store the unique class labels (e.g., 0 and 1)
        self._classes = np.unique(y)
        if len(self._classes) != 2:
            raise ValueError("Perceptron is a binary classifier. Please provide data with 2 classes.")

        # Initialize weights and bias to zeros
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Ensure labels are 0 and 1
        y_ = np.where(y == self._classes[0], 0, 1)

        # Perceptron training loop
        for _ in range(self.n_iters):
            # Loop over all samples
            for idx, x_i in enumerate(X):
                y_true = y_[idx]
                
                # Calculate linear output: w · x + b
                linear_output = np.dot(x_i, self.weights) + self.bias
                
                # Make prediction using step function
                y_pred = self._unit_step_func(linear_output)
                
                # Perceptron update rule:
                # w_new = w_old + lr * (y_true - y_pred) * x
                # b_new = b_old + lr * (y_true - y_pred)
                update = self.lr * (y_true - y_pred)
                
                self.weights += update * x_i
                self.bias += update

    def predict(self, X):
        """
        Predicts class labels for new data (X).

        Parameters
        ----------
        X : np.array, shape (n_samples, n_features)
            Data to predict on.

        Returns
        -------
        np.array
            Predicted class labels (original format, e.g., 0 or 1).
        """
        if self.weights is None or self.bias is None:
            raise RuntimeError("Classifier has not been trained. Call fit() first.")
            
        linear_output = np.dot(X, self.weights) + self.bias
        y_pred_step = self._unit_step_func(linear_output)
        
        # Map predictions from 0, 1 back to the original class labels
        final_preds = np.where(y_pred_step == 0, self._classes[0], self._classes[1])
        
        return final_preds

# --- Example Usage ---

def plot_decision_boundary(X, y, model, title="Perceptron Decision Boundary"):
    """
    Helper function to visualize the decision boundary of the Perceptron.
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
    w = model.weights
    b = model.bias
    
    if w is None or b is None:
        plt.title("Model not trained")
        plt.show()
        return
        
    # Check if weights are valid for plotting
    if w[1] == 0:
        print("Cannot plot decision boundary (vertical line or w1=0).")
        return

    # Calculate hyperplane values
    # Decision boundary: w.x + b = 0  =>  w0*x0 + w1*x1 + b = 0
    # x1 = (-w0*x0 - b) / w1
    x1_db = (-w[0] * xx - b) / w[1]
    
    # Plot the hyperplane
    plt.plot(xx, x1_db, 'r-', lw=3, label='Decision Boundary')
    
    # Create filled regions for the two classes
    Z = model.predict(xy).reshape(XX.shape)
    # Use the original class labels for the contour plot
    levels = [-0.5, 0.5, 1.5] if np.array_equal(model._classes, [0, 1]) else [model._classes[0]-0.5, np.mean(model._classes), model._classes[1]+0.5]
    plt.contourf(XX, YY, Z, cmap='viridis', alpha=0.2, levels=levels)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.show()

if __name__ == "__main__":
    
    # 1. Generate linearly separable data
    # Perceptrons are only guaranteed to converge on linearly separable data
    X, y = make_blobs(
        n_samples=150, 
        n_features=2, 
        centers=2, 
        cluster_std=1.0, 
        random_state=42
    )

    # 2. Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=123
    )

    # 3. Initialize and train the Perceptron
    print("Training the Perceptron classifier...")
    p = Perceptron(learning_rate=0.01, n_iters=100)
    p.fit(X_train, y_train)
    print("Training complete.")

    # 4. Make predictions
    y_pred = p.predict(X_test)

    # 5. Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test set: {accuracy * 100:.2f}%")

    # 6. Visualize the result (using the training data for a clearer plot)
    try:
        plot_decision_boundary(X_train, y_train, p)
    except Exception as e:
        print(f"Could not plot boundary: {e}")
