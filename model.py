import fastf1
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('cache', exist_ok=True)
fastf1.Cache.enable_cache('cache')

TRACK_INFO = {
    'Australian Grand Prix':    {'street': 0, 'length': 5.278, 'corners': 16, 'drs_zones': 4},
    'Chinese Grand Prix':       {'street': 0, 'length': 5.451, 'corners': 16, 'drs_zones': 2},
    'Japanese Grand Prix':      {'street': 0, 'length': 5.807, 'corners': 18, 'drs_zones': 1},
    'Miami Grand Prix':         {'street': 0, 'length': 5.412, 'corners': 19, 'drs_zones': 3},
    'Canadian Grand Prix':      {'street': 1, 'length': 4.361, 'corners': 14, 'drs_zones': 2},
    'Monaco Grand Prix':        {'street': 1, 'length': 3.337, 'corners': 19, 'drs_zones': 1},
    'Spanish Grand Prix':       {'street': 0, 'length': 4.657, 'corners': 16, 'drs_zones': 2},
    'Austrian Grand Prix':      {'street': 0, 'length': 4.318, 'corners': 10, 'drs_zones': 3},
    'British Grand Prix':       {'street': 0, 'length': 5.891, 'corners': 18, 'drs_zones': 2},
    'Belgian Grand Prix':       {'street': 0, 'length': 7.004, 'corners': 19, 'drs_zones': 2},
    'Hungarian Grand Prix':     {'street': 0, 'length': 4.381, 'corners': 14, 'drs_zones': 1},
    'Dutch Grand Prix':         {'street': 0, 'length': 4.259, 'corners': 14, 'drs_zones': 2},
    'Italian Grand Prix':       {'street': 0, 'length': 5.793, 'corners': 11, 'drs_zones': 2},
    'Azerbaijan Grand Prix':    {'street': 1, 'length': 6.003, 'corners': 20, 'drs_zones': 2},
    'Singapore Grand Prix':     {'street': 1, 'length': 4.940, 'corners': 23, 'drs_zones': 3},
    'United States Grand Prix': {'street': 0, 'length': 5.513, 'corners': 20, 'drs_zones': 2},
    'Mexico City Grand Prix':   {'street': 0, 'length': 4.304, 'corners': 17, 'drs_zones': 2},
    'São Paulo Grand Prix':     {'street': 0, 'length': 4.309, 'corners': 15, 'drs_zones': 2},
    'Las Vegas Grand Prix':     {'street': 1, 'length': 6.201, 'corners': 17, 'drs_zones': 2},
    'Qatar Grand Prix':         {'street': 0, 'length': 5.380, 'corners': 16, 'drs_zones': 2},
    'Abu Dhabi Grand Prix':     {'street': 0, 'length': 5.281, 'corners': 16, 'drs_zones': 2},
}

def get_race_features(round_num, event_name):
    print(f"  Loading race data for Round {round_num}...")
    session = fastf1.get_session(2026, round_num, 'R')
    session.load(telemetry=False, weather=False)

    results = session.results[[
        'DriverNumber', 'Abbreviation', 'FullName',
        'Position', 'Points', 'TeamName', 'GridPosition', 'Status'
    ]].copy()

    if results.empty or len(results) == 0:
        return pd.DataFrame()

    results['Round'] = round_num
    results['EventName'] = event_name
    results['DNF'] = (~results['Status'].astype(str).str.contains('Finished|Lap', na=False)).astype(int)
    results['Position'] = pd.to_numeric(results['Position'], errors='coerce')
    results['GridPosition'] = pd.to_numeric(results['GridPosition'], errors='coerce')
    results['PositionsGained'] = results['GridPosition'] - results['Position']

    try:
        laps = session.laps
        if laps is not None and len(laps) > 0:
            pit_stops = laps.groupby('DriverNumber')['PitOutTime'].count().reset_index()
            pit_stops.columns = ['DriverNumber', 'PitStops']
            results = results.merge(pit_stops, on='DriverNumber', how='left')

            valid_laps = laps[laps['LapTime'].notna()].copy()
            if len(valid_laps) > 0:
                valid_laps['LapSeconds'] = valid_laps['LapTime'].dt.total_seconds()
                driver_median = valid_laps.groupby('DriverNumber')['LapSeconds'].agg(['median', 'std']).reset_index()
                driver_median.columns = ['DriverNumber', 'MedianLapTime', 'LapConsistency']
                winner_median = driver_median['MedianLapTime'].min()
                driver_median['LapTimePctFromWinner'] = ((driver_median['MedianLapTime'] - winner_median) / winner_median) * 100
                results = results.merge(driver_median, on='DriverNumber', how='left')

            fastest_laps = laps.groupby('DriverNumber')['LapTime'].min().reset_index()
            fastest_laps = fastest_laps.sort_values('LapTime').reset_index(drop=True)
            fastest_laps['FastestLapRank'] = fastest_laps.index + 1
            results = results.merge(fastest_laps[['DriverNumber', 'FastestLapRank']], on='DriverNumber', how='left')
        else:
            results['PitStops'] = np.nan
            results['MedianLapTime'] = np.nan
            results['LapConsistency'] = np.nan
            results['LapTimePctFromWinner'] = np.nan
            results['FastestLapRank'] = np.nan
    except Exception as e:
        print(f"  Could not load lap features: {str(e)[:50]}")
        results['PitStops'] = np.nan
        results['MedianLapTime'] = np.nan
        results['LapConsistency'] = np.nan
        results['LapTimePctFromWinner'] = np.nan
        results['FastestLapRank'] = np.nan

    return results

def get_quali_features(round_num):
    print(f"  Loading qualifying data for Round {round_num}...")
    try:
        quali = fastf1.get_session(2026, round_num, 'Q')
        quali.load(telemetry=False, weather=False)
        results = quali.results[['DriverNumber', 'Position', 'Q1', 'Q2', 'Q3']].copy()
        results.columns = ['DriverNumber', 'QualiPosition', 'Q1Time', 'Q2Time', 'Q3Time']

        pole_time = None
        for col in ['Q3Time', 'Q2Time', 'Q1Time']:
            valid = results[col].dropna()
            if len(valid) > 0:
                pole_time = valid.min()
                break

        if pole_time is not None:
            def get_gap(row):
                for col in ['Q3Time', 'Q2Time', 'Q1Time']:
                    if pd.notna(row[col]):
                        return (row[col] - pole_time).total_seconds()
                return np.nan
            results['QualiGapToPole'] = results.apply(get_gap, axis=1)
        else:
            results['QualiGapToPole'] = np.nan

        results['MadeQ3'] = results['Q3Time'].notna().astype(int)
        return results[['DriverNumber', 'QualiPosition', 'QualiGapToPole', 'MadeQ3']]
    except Exception as e:
        print(f"  Could not load quali: {str(e)[:50]}")
        return pd.DataFrame()
def get_sprint_features(round_num):
    print(f"  Loading sprint data for Round {round_num}...")
    try:
        sprint = fastf1.get_session(2026, round_num, 'S')
        sprint.load(telemetry=False, weather=False)
        results = sprint.results[['DriverNumber', 'Position', 'Points']].copy()
        results.columns = ['DriverNumber', 'SprintPosition', 'SprintPoints']
        results['SprintPosition'] = pd.to_numeric(results['SprintPosition'], errors='coerce')
        return results
    except Exception as e:
        print(f"  No sprint for Round {round_num}")
        return pd.DataFrame()
def build_dataset():
    all_data = []
    schedule = fastf1.get_event_schedule(2026, include_testing=False)

    for _, event in schedule.iterrows():
        round_num = event['RoundNumber']
        event_name = event['EventName']
        print(f"\nProcessing Round {round_num} - {event_name}")

        try:
            race_df = get_race_features(round_num, event_name)
            if race_df.empty or len(race_df) == 0:
                print(f"  Skipped - no race data")
                continue

            quali_df = get_quali_features(round_num)
            if not quali_df.empty:
                race_df = race_df.merge(quali_df, on='DriverNumber', how='left')
            else:
                race_df['QualiPosition'] = np.nan
                race_df['QualiGapToPole'] = np.nan
                race_df['MadeQ3'] = np.nan
            sprint_df = get_sprint_features(round_num)
            if not sprint_df.empty:
                race_df = race_df.merge(sprint_df, on='DriverNumber', how='left')
                race_df['SprintPosition'] = race_df['SprintPosition'].fillna(0)
                race_df['SprintPoints'] = race_df['SprintPoints'].fillna(0)
            else:
                race_df['SprintPosition'] = 0
                race_df['SprintPoints'] = 0

            track = TRACK_INFO.get(event_name, {'street': 0, 'length': 5.0, 'corners': 15, 'drs_zones': 2})
            race_df['IsStreetCircuit'] = track['street']
            race_df['TrackLength'] = track['length']
            race_df['NumCorners'] = track['corners']
            race_df['DRSZones'] = track['drs_zones']

            all_data.append(race_df)
            print(f"  Loaded successfully!")

        except Exception as e:
            print(f"  Skipped - {str(e)[:80]}")

    if not all_data:
        return pd.DataFrame()

    df = pd.concat(all_data, ignore_index=True)

    df = df.sort_values(['Abbreviation', 'Round'])
    df['DriverAvgPos'] = df.groupby('Abbreviation')['Position'].transform(lambda x: x.expanding().mean())
    df['DriverRolling3'] = df.groupby('Abbreviation')['Position'].transform(lambda x: x.rolling(3, min_periods=1).mean())
    df['TeamAvgPos'] = df.groupby('TeamName')['Position'].transform(lambda x: x.expanding().mean())
    df['PointsTrend'] = df.groupby('Abbreviation')['Points'].transform(lambda x: x.diff().fillna(0))
    df['TeamAvgGrid'] = df.groupby(['Round', 'TeamName'])['GridPosition'].transform('mean')
    df['GridVsTeammate'] = df['GridPosition'] - df['TeamAvgGrid']

    return df

def get_driver_standings(df):
    standings = df.groupby(['Abbreviation', 'FullName', 'TeamName'])['Points'].sum().reset_index()
    standings = standings.sort_values('Points', ascending=False).reset_index(drop=True)
    standings.index += 1
    standings.index.name = 'Position'
    return standings

def get_constructor_standings(df):
    standings = df.groupby('TeamName')['Points'].sum().reset_index()
    standings = standings.sort_values('Points', ascending=False).reset_index(drop=True)
    standings.index += 1
    standings.index.name = 'Position'
    return standings

def train_model():
    print("Starting upgraded F1 Predictor model...")
    df = build_dataset()

    if df.empty:
        print("No data available!")
        return

    print(f"\nTotal rows: {len(df)}")
    df['Position'] = pd.to_numeric(df['Position'], errors='coerce')
    df = df.dropna(subset=['Position'])
    df['Top3'] = (df['Position'] <= 3).astype(int)

    print("\nDRIVER STANDINGS:")
    driver_standings = get_driver_standings(df)
    print(driver_standings[['FullName', 'TeamName', 'Points']].to_string())

    print("\nCONSTRUCTOR STANDINGS:")
    constructor_standings = get_constructor_standings(df)
    print(constructor_standings.to_string())

    le_driver = LabelEncoder()
    le_team = LabelEncoder()
    df['DriverCode'] = le_driver.fit_transform(df['Abbreviation'])
    df['TeamCode'] = le_team.fit_transform(df['TeamName'])

    features = [
        'Round', 'DriverCode', 'TeamCode',
        'GridPosition', 'PositionsGained', 'DNF',
        'PitStops', 'LapTimePctFromWinner', 'LapConsistency', 'FastestLapRank',
        'QualiGapToPole', 'MadeQ3',
        'IsStreetCircuit', 'TrackLength', 'NumCorners', 'DRSZones',
        'DriverAvgPos', 'DriverRolling3', 'TeamAvgPos',
        'PointsTrend', 'GridVsTeammate', 
        'SprintPosition', 'SprintPoints',
    ]

    X = df[features].fillna(df[features].median())
    y_class = df['Top3']
    y_reg = df['Position']

    classifier = RandomForestClassifier(n_estimators=200, random_state=42, min_samples_leaf=2)
    classifier.fit(X, y_class)

    regressor = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)
    regressor.fit(X, y_reg)

    importance = pd.DataFrame({
        'Feature': features,
        'Importance': classifier.feature_importances_
    }).sort_values('Importance', ascending=False)
    print("\nFEATURE IMPORTANCE:")
    print(importance.to_string())

    with open('model.pkl', 'wb') as f:
        pickle.dump((classifier, regressor, df, driver_standings, constructor_standings, le_driver, le_team, features), f)

    print("\nModel trained and saved!")

if __name__ == '__main__':
    train_model()