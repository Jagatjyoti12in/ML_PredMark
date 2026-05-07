import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Dataset
data = {
    'Hours': [1,2,3,4,5,6,7,8],
    'Marks': [10,20,30,40,50,60,70,80]
}
# data = pd.read_csv(r'C:\Users\Jagatjyoti\Jagat_Code\07-05-2026\StudentMarkPred\student_info.csv')

df = pd.DataFrame(data)


X = df[['Hours']]
y = df['Marks']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, 'model.pkl')

print("Model Saved Successfully")