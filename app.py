from flask import Flask, jsonify, render_template
import pickle
import os
import pandas as pd
import numpy as np
import fastf1

app = Flask(__name__)

def load_model():
    if not os.path.exists('model.pkl'):
        return None, None, None, None, None, None, None, None
    with open('model.pkl', 'rb') as f:
        return pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/races')
def races():
    schedule = fastf1.get_event_schedule(2026, include_testing=False)
    race_list = []
    for _, event in schedule.iterrows():
        race_list.append({
            'round': int(event['RoundNumber']),
            'name': event['EventName'],
            'country': event['Country'],
            'date': str(event['EventDate'])[:10]
        })
    return jsonify({'races': race_list})

@app.route('/standings')
def standings():
    classifier, regressor, df, driver_standings, constructor_standings, le_driver, le_team, features = load_model()
    if classifier is None:
        return jsonify({'error': 'Model not trained yet. Run model.py first!'})
    drivers = driver_standings.reset_index().to_dict(orient='records')
    constructors = constructor_standings.reset_index().to_dict(orient='records')
    return jsonify({'drivers': drivers, 'constructors': constructors})

@app.route('/results/<int:round_num>')
def results(round_num):
    try:
        session = fastf1.get_session(2026, round_num, 'R')
        session.load(telemetry=False, weather=False)
        res = session.results[['Abbreviation', 'FullName', 'TeamName', 'Position', 'Points', 'Status']].copy()
        res['Position'] = pd.to_numeric(res['Position'], errors='coerce')
        res = res.dropna(subset=['Position'])
        res = res.sort_values('Position')
        race_list = []
        for _, row in res.iterrows():
            race_list.append({
                'position': int(row['Position']),
                'driver': row['FullName'],
                'abbreviation': row['Abbreviation'],
                'team': row['TeamName'],
                'points': float(row['Points']),
                'status': str(row['Status'])
            })
        return jsonify({'results': race_list, 'round': round_num})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/sprint_results/<int:round_num>')
def sprint_results(round_num):
    try:
        session = fastf1.get_session(2026, round_num, 'S')
        session.load(telemetry=False, weather=False)
        res = session.results[['Abbreviation', 'FullName', 'TeamName', 'Position', 'Points', 'Status']].copy()
        res['Position'] = pd.to_numeric(res['Position'], errors='coerce')
        res = res.dropna(subset=['Position'])
        res = res.sort_values('Position')
        sprint_list = []
        for _, row in res.iterrows():
            sprint_list.append({
                'position': int(row['Position']),
                'driver': row['FullName'],
                'abbreviation': row['Abbreviation'],
                'team': row['TeamName'],
                'points': float(row['Points']),
                'status': str(row['Status'])
            })
        return jsonify({'results': sprint_list, 'round': round_num, 'has_sprint': True})
    except Exception as e:
        return jsonify({'has_sprint': False, 'error': str(e)})
    
@app.route('/predict/<int:round_num>')
def predict(round_num):
    classifier, regressor, df, driver_standings, constructor_standings, le_driver, le_team, features = load_model()
    if classifier is None:
        return jsonify({'error': 'Model not trained yet. Run model.py first!'})

    latest = df.sort_values('Round', ascending=False)
    drivers = latest.drop_duplicates('Abbreviation')[['Abbreviation', 'FullName', 'TeamName']].copy()

    known_drivers = list(le_driver.classes_)
    known_teams = list(le_team.classes_)
    drivers = drivers[drivers['Abbreviation'].isin(known_drivers)]
    drivers = drivers[drivers['TeamName'].isin(known_teams)]
    drivers['DriverCode'] = le_driver.transform(drivers['Abbreviation'])
    drivers['TeamCode'] = le_team.transform(drivers['TeamName'])
    drivers['Round'] = round_num

    avg_features = df.groupby('Abbreviation')[features].mean().reset_index()
    drivers = drivers.merge(avg_features, on='Abbreviation', how='left', suffixes=('', '_avg'))

    X = pd.DataFrame()
    for f in features:
        if f in drivers.columns:
            X[f] = drivers[f].values
        else:
            X[f] = df[f].median()

    X['Round'] = round_num
    X['DriverCode'] = drivers['DriverCode'].values
    X['TeamCode'] = drivers['TeamCode'].values
    X = X[features].fillna(df[features].median())

    drivers['PredictedPosition'] = regressor.predict(X)
    drivers['Top3Prob'] = classifier.predict_proba(X)[:, 1]

    full_order = drivers.sort_values('PredictedPosition').reset_index(drop=True)
    full_order['PredictedRank'] = full_order.index + 1

    result = []
    for _, row in full_order.iterrows():
        result.append({
            'position': int(row['PredictedRank']),
            'driver': row['FullName'],
            'abbreviation': row['Abbreviation'],
            'team': row['TeamName'],
            'confidence': f"{row['Top3Prob']*100:.1f}%",
            'predicted_pos': round(float(row['PredictedPosition']), 1)
        })

    return jsonify({'prediction': result, 'round': round_num})

if __name__ == '__main__':
    app.run(debug=True)