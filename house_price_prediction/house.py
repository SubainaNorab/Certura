from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

data=fetch_california_housing()
# print(data)
X=data.data
y=data.target

#split data
Xtrain,Xtest,yTrain,yTest=train_test_split(X,y,test_size=0.2)

#train
model=LinearRegression()
model.fit(Xtrain,yTrain)

#evaluation
yPred = model.predict(Xtest)

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(yTest, yPred))
print("Root Mean Squared Error (RMSE):", rmse)

# Plot predictions vs actual values
plt.figure(figsize=(8, 6))
plt.scatter(yTest, yPred, alpha=0.5)
plt.plot([yTest.min(), yTest.max()], [yTest.min(), yTest.max()], 'r--', label='Ideal Fit')
plt.xlabel('Actual Median House Value')
plt.ylabel('Predicted Median House Value')
plt.title('Predicted vs. Actual Values')
plt.legend()
plt.grid(True)
plt.show()