import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt

#Load the dataset
train_data = pd.read_excel('data/iris_train.xlsx')
test_data  = pd.read_excel('data/iris_test.xlsx')
test_data.to_csv("data/test_data.csv", index = False)
train_data.to_csv("data/train_data.csv", index = False)
df = pd.read_csv("data/train_data.csv")
dft = pd.read_csv("data/test_data.csv")

#separate feature and labels
X = df.iloc[:,:-1]
y = df.iloc[:,-1]

X_test = dft.iloc[:,:-1]

# Train the model
model =RandomForestClassifier(random_state=42)
model.fit(X,y)

# Run interface
predictions = model.predict(X_test)
print("Prediction:",predictions)


y_test = dft.iloc[:,-1]
actual = y_test.values

count = 0
for i in range(0,len(actual)):
    if actual[i] == predictions[i]:
        count = count + 1
print("Accuracy:",(count*100)/len(y_test))

sns.heatmap(X.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Matrix")
plt.show()


from sklearn.tree import export_text
tree_rules = export_text(model.estimators_[0], feature_names=list(X.columns))
print(tree_rules)
