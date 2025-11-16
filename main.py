import pandas as pd
import numpy as np

train = pd.read_csv('./data/train.csv')

# print(train.info())
'''
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 8693 entries, 0 to 8692
Data columns (total 14 columns):
 #   Column        Non-Null Count  Dtype
---  ------        --------------  -----
 0   PassengerId   8693 non-null   object - number string - to drop
 1   HomePlanet    8492 non-null   object - Europa/Earth/Mars - to encode
 2   CryoSleep     8476 non-null   object - False or True - string - to encode
 3   Cabin         8494 non-null   object - B/0/P stuff like that - to drop
 4   Destination   8511 non-null   object - [TRAPPIST-1e,55 Cancri e,PSO J318.5-22] - to encode
 5   Age           8514 non-null   float64
 6   VIP           8490 non-null   object - True or False - string - to encode
 7   RoomService   8512 non-null   float64 - amount billed
 8   FoodCourt     8510 non-null   float64 - ,,
 9   ShoppingMall  8485 non-null   float64 - ,,
 10  Spa           8510 non-null   float64 - ,,
 11  VRDeck        8505 non-null   float64 - ,,
 12  Name          8493 non-null   object - First and Last name - to drop
 13  Transported   8693 non-null   bool - target bool
dtypes: bool(1), float64(6), object(7)
memory usage: 891.5+ KB
None
'''

train=train.drop(labels=['PassengerId','Cabin','Name'],axis=1)

numeric_features = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
categorical_features = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_transformer = Pipeline([('imputer',SimpleImputer(missing_values=np.nan, strategy='median')),('scaler',StandardScaler())])

categorical_transformer = Pipeline([('imputer',SimpleImputer(missing_values=np.nan, strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore'))])

from sklearn.compose import ColumnTransformer

cltf = ColumnTransformer(transformers=[('numeric',numeric_transformer,numeric_features),('categorical', categorical_transformer, categorical_features)])

from sklearn.decomposition import PCA
from xgboost.sklearn import XGBClassifier

pipe = Pipeline([('preprocessor', cltf),('pca', PCA()),('model',XGBClassifier())])

from sklearn.model_selection import GridSearchCV

params = {
   'pca__n_components': [0.9,0.95],
   'model__max_depth': [3,5],
   'preprocessor__numeric__imputer__strategy': ['median', 'mean', 'most_frequent']
}

model = GridSearchCV(pipe, param_grid=params)

X_train, y_train = train.drop('Transported', axis=1), train['Transported']

model.fit(X_train,y_train)

# print(model.best_params_)
# {'model__max_depth': 3, 'pca__n_components': 0.9, 'preprocessor__numeric__imputer__strategy': 'median'}

import joblib

joblib.dump(model, 'spaceship_titanic')

print(X_train.columns)