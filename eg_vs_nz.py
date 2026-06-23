from sklearn.ensemble import RandomForestRegressor as forest
import pandas as pd
data = pd.read_csv("eg_vs_nz.csv")
train_data = data.iloc[0:21]
x = train_data[['year','is_neutral','is_home','home_fifa_ranking','away_fifa_ranking']]
y = train_data[['home_team_goals','away_team_goals']]
model = forest(random_state = 1)
model.fit(x,y)
xt = data.iloc[[21]][['year','is_neutral','is_home','home_fifa_ranking','away_fifa_ranking']]
print(f"The score is: Egypt {int(model.predict(xt).round()[0][0])} - {int(model.predict(xt).round()[0][1])} New Zealand")