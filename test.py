import pandas as pd

test = pd.read_csv('./data/test.csv')
output = test
X_test = test.drop(labels=['PassengerId','Cabin','Name'],axis=1)

# X_test, y_test = test.drop('Transported',axis=1),test['Transported']

print(X_test.columns)

import joblib

model = joblib.load('spaceship_titanic')

y_pred = model.best_estimator_.predict(X_test)
y_pred = y_pred.astype(bool)

output = pd.DataFrame(data={'PassengerId': test['PassengerId'],'Transported': y_pred})

print(output.columns)

output.to_csv('submission.csv',index=False)