import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_model():
    print("Loading data...")
    df = pd.read_csv('heart_statlog_cleveland_hungary_final.csv')
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    accuracy = model.score(X_test, y_test)
    print(f"Model trained successfully! Test Accuracy: {accuracy*100:.2f}%")
    
    model_filename = 'heart_disease_model.pkl'
    joblib.dump(model, model_filename)
    print(f"Model saved to {model_filename}")

if __name__ == '__main__':
    train_model()
