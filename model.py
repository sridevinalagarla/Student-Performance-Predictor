import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("student_data.csv")

# Input and output
X = data[['StudyHours', 'Attendance', 'PreviousMarks', 'Assignments']]
y = data['FinalScore']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained successfully!")