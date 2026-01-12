import pandas as pd
import matplotlib
matplotlib.use('Agg') # Essential: Fixes "UserWarning: Starting a Matplotlib GUI outside of the main thread"
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

# Sklearn modules
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, silhouette_score

def get_plot_as_base64():
    """Helper: Save current plot to base64 string for HTML embedding"""
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    return f"data:image/png;base64,{plot_url}"

def run_analysis(dataset_name='iris'):
    results = {}

    # --- 1. DATA PREP ---
    if dataset_name == 'iris':
        data = load_iris()
    else:
        data = load_breast_cancer()
        
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    target_names = data.target_names
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # --- 2. SUPERVISED (Random Forest) ---
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Metrics
    results['supervised_acc'] = f"{accuracy_score(y_test, y_pred):.4f}"
    results['classification_report'] = classification_report(y_test, y_pred, target_names=target_names)
    
    # Plot: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Supervised: Confusion Matrix')
    results['plot_supervised'] = get_plot_as_base64()

    # --- 3. UNSUPERVISED (K-Means) ---
    n_clusters = len(target_names)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Metrics
    results['silhouette_score'] = f"{silhouette_score(X_scaled, clusters):.4f}"
    
    # Plot: Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap='viridis', edgecolor='k')
    axes[0].set_title('Actual Labels (Ground Truth)')
    axes[1].scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis', edgecolor='k')
    axes[1].set_title('Unsupervised Clusters (K-Means)')
    results['plot_unsupervised'] = get_plot_as_base64()
    
    return results