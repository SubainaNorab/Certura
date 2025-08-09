import seaborn as sb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

titanic = sb.load_dataset('titanic')

# relevant features & handle missing values
data = titanic[['pclass', 'sex', 'age', 'fare', 'embarked', 'survived']].dropna()

# Encoding
label_encoders = {}
for col in ['sex', 'embarked']:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

#  Split 
X = data.drop('survived', axis=1)
y = data['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#  Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)


importances = rf.feature_importances_
feature_names = X.columns

#  Visualization
plt.figure(figsize=(8, 5))
plt.barh(feature_names, importances, color='skyblue')
plt.xlabel("Feature Importance Score")
plt.ylabel("Features")
plt.title("Random Forest Feature Importances (Titanic Dataset)")
plt.gca().invert_yaxis()  # Largest at the top
plt.show()