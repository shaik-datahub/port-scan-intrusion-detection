from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

def build_random_forest():
    """Builds a Random Forest model."""
    return RandomForestClassifier(n_estimators=100, random_state=42)

def build_svm():
    """Builds a Support Vector Machine model."""
    return SVC(kernel='rbf', random_state=42)

def build_ann(input_dim):
    """Builds an Artificial Neural Network model using scikit-learn."""
    # Using MLPClassifier to avoid TensorFlow dependency on Python 3.14
    return MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', max_iter=200, random_state=42)

def build_cnn(input_dim):
    """Placeholder for CNN model. 
    Note: TensorFlow does not yet support Python 3.14. 
    We will handle this gracefully in the evaluation script.
    """
    return None
