# ====================
# Import Libraries
# ====================
import plotly.express as px
import pandas as pd 
from pandas.plotting import scatter_matrix
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns 
import warnings
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor , plot_tree
import time

pd.set_option("display.max.rows",None)
warnings.filterwarnings('ignore')
sns.set_style("darkgrid")
matplotlib.rcParams['font.size']=14
matplotlib.rcParams['figure.figsize']=(12,8)
matplotlib.rcParams['figure.facecolor'] ="#43534500"

# ====================
# Read csv File
# ====================
boston =pd.read_csv("BostonHousing.csv")

# ====================
# sanity checking
# ====================

# ====================
# Exploratory Data Analysis
# ====================

# heatmap
# numeric_df=boston.select_dtypes(include=['int64','float64']).corr()
# numeric_df.corr()['medv'].sort_values(ascending =False)
# plt.figure(facecolor="#37646633")
# sns.heatmap(numeric_df,annot=True)
# plt.yticks(fontsize=8)
# plt.show()

# scatter_matrix
# sample= ['crim','zn','indus','chas','nox','medv']
# scatter_matrix(boston[sample],figsize=(14,10))
# plt.show()

# sample2=['rm','age','dis','rad','tax','ptratio','b','lstat','medv']
# scatter_matrix(boston[sample2])
# plt.show()


# boston.plot(kind="scatter",x="rm",y="medv",grid=True)
# plt.show()

# Split Data
train_val_df , test_df=train_test_split(boston,test_size=0.2,random_state=42)
train_df,val_df=train_test_split(train_val_df,test_size=0.25,random_state=42)

print(f"Training set: {train_df.shape}")
print(f"Validation set: {val_df.shape}")
print(f"Testing set: {test_df.shape}")

input_cols= list(train_df.columns)[:-1]
target_col = "medv"
print(input_cols)

train_inputs = train_df[input_cols].copy()
train_target = train_df[target_col]

val_inputs = val_df[input_cols].copy()
val_target = val_df[target_col]

test_inputs = test_df[input_cols].copy()
test_target = test_df[target_col]


# imputation and Scaling
numeric_cols = input_cols
imputer = SimpleImputer(strategy='mean').fit(train_df[numeric_cols])

train_inputs[numeric_cols] =imputer.transform(train_inputs[numeric_cols])
val_inputs[numeric_cols] =imputer.transform(val_inputs[numeric_cols])
test_inputs[numeric_cols] =imputer.transform(test_inputs[numeric_cols])



# Scaling normalization 
scale= MinMaxScaler()
train_inputs[numeric_cols] =scale.fit_transform(train_inputs[numeric_cols])
val_inputs[numeric_cols] =scale.fit_transform(val_inputs[numeric_cols])
test_inputs[numeric_cols] =scale.fit_transform(test_inputs[numeric_cols])

print(f"train_inputs:{train_inputs.shape}")
print(f"train_target:{train_target.shape}")
print(f"val_inputs:{val_inputs.shape}")
print(f"val_target:{val_target.shape}")
print(f"test_inputs:{test_inputs.shape}")
print(f"test_target:{test_target.shape}")

x_train=train_inputs[numeric_cols]
x_val=val_inputs[numeric_cols]
x_test=test_inputs[numeric_cols]

# LinearRegression
lin = LinearRegression(n_jobs=-1).fit(x_train,train_target)
lin.score(x_train,train_target)
# lin.score(x_val,val_target)
# lin.score(x_test,test_target)
train_preds = lin.predict(x_train)

# Training a decisionTreeRegression
tree =DecisionTreeRegressor(random_state=42).fit(x_train,train_target)
tree_train_pred=tree.predict(x_train)


# Virtualization
plot_tree(tree,feature_names=x_train.columns,max_depth=2,filled=True)
plt.show()

print(tree.tree_.max_depth)

importance_df =pd.DataFrame({
    'feature': x_train.columns,
    'importance': tree.feature_importances_
}).sort_values('importance',ascending=False)

start_time = time.time()
plt.title("Feature Importance")
plt.figure(facecolor="#55555555")
sns.barplot(data=importance_df.head(10),x= "importance",y="feature",saturation= 0.75,palette = 'husl')
plt.show()
print(f"Execution Time {time.time() - start_time} s")


