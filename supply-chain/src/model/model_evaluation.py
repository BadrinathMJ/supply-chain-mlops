from pathlib import Path
import time
import joblib
from pathlib import Path
import logging
import pandas as pd
import yaml
import pickle
from prophet import Prophet
from xgboost import XGBRegressor
import numpy as np
import pmdarima as pm
# logging configuration
logger = logging.getLogger('model_building')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_building_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)
def load_params(params_path:str)->dict:
    """Load parameters from YAML file"""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)

        logger.debug('Parameters loaded from %s', params_path)
        return params
    except Exception as e:
        logger.error('Failed to load params: %s', e)
        raise

def encode_ids(df: pd.DataFrame):
    # Stable integer encodings for IDs (global model)
    df = df.copy()
    df["store_enc"] = df["store_id"].astype("category").cat.codes.astype(int)
    df["sku_enc"]   = df["sku_id"].astype("category").cat.codes.astype(int)
    return df


def predict_prophet(saved_model_path:Path, dates: pd.DatetimeIndex) -> pd.Series:
    #Load model weights
    with open(saved_model_path, "rb") as f:
        m = pickle.load(f)

    future = pd.DataFrame({"ds": pd.to_datetime(dates)})
    fc = m.predict(future)
    return pd.Series(fc["yhat"].values, index=pd.to_datetime(fc["ds"]))

def predict_arima(saved_model_path:Path, n_periods: int, start_after: pd.Timestamp) -> pd.Series:
    model = joblib.load(saved_model_path)  # load trained ARIMA model
    # model = pm.arima.load_arima(saved_model_path)
    fc = model.predict(n_periods=n_periods)
    fut_index = pd.date_range(start=pd.to_datetime(start_after) + pd.Timedelta(days=7),
                              periods=n_periods, freq="W-MON")
    return pd.Series(fc, index=fut_index)

def predict_xgb(saved_model_path: Path, X_matrix):
    model = XGBRegressor()
    model.load_model(str(saved_model_path))  # load trained xgb model
    preds = model.predict(X_matrix)
    return preds

def run():
    #--------------------- EVALUATION ON TEST -----------------
    # Test period (real dates with actuals)
    BASE_DIR = Path(__file__).resolve().parent.parent
    params_path = BASE_DIR / "../params.yaml"
    params = load_params(params_path)
     #inputs
    test_weeks = int(params['model_building']['test_weeks'])
    PREPROCESSED = params["data_preprocessing"]["preprocessed_folder"]
    PREPROCESSED_DATA_PATH = BASE_DIR / PREPROCESSED
    #Trained model weights paths
    PROPHET_PATH = params['models']['prophet']
    PROPHET_PATH = BASE_DIR / PROPHET_PATH
    ARIMA_PATH = params['models']['arima']
    ARIMA_PATH = BASE_DIR / ARIMA_PATH
    XGB_PATH = params['models']['xgb']
    XGB_PATH = BASE_DIR / XGB_PATH
    feat_path = PREPROCESSED_DATA_PATH / "features_store_sku_week.csv"
    feat = pd.read_csv(feat_path, parse_dates=["week_start"]).sort_values(["store_id", "sku_id", "week_start"])
    print(feat.tail())
    print(feat.shape)
    # ---- Train/Test split dates (GLOBAL)
    last = feat["week_start"].max()
    split_date = last - pd.Timedelta(weeks=test_weeks)
    test_period = pd.date_range(
        start=split_date + pd.Timedelta(days=7),
        end = last,
        freq="W-MON"
    )
    feat = encode_ids(feat)
    #Grid all (stores and SKUs)
    cols = [c for c in feat.columns if c.startswith(('lag_','ma_'))] + ['store_enc','sku_enc','weekofyear', 'month','is_promo','discount_pct']
    uniq = feat[cols].drop_duplicates().reset_index(drop=True)
    test_grid = uniq.assign(key=1).merge(
        pd.DataFrame({"week_start":test_period, "key":1}), on="key"
    ).drop(columns='key')
    test_grid = test_grid.dropna()
    #Attach actual test 
    test_grid = test_grid[test_grid['week_start'].isin(test_period)]
    X_test_grid = test_grid[cols]
    print(test_grid.head())
    print(test_grid.shape)
    test_grid = test_grid.drop_duplicates()
    test_grid = test_grid.dropna()
    print(test_grid.head())
    print(test_grid.shape)
    # # Features for XGB predict
    # cols = [c for c in feat.columns if c.startswith(('lag_','ma_'))] + ['store_enc','sku_enc','weekofyear', 'month','is_promo','discount_pct']
    # test_actual_xgb = feat[feat['week_start'].isin(test_period)][cols]
    
    # # test_grid = test_grid.merge(test_actual, on=['store_id','sku_id','week_start'], how='left')
    
    
    # X_test_grid = test_actual_xgb[cols]

    test_grid['xgb_pred'] = np.maximum(predict_xgb(XGB_PATH, X_test_grid),0.0)
    # Prophet & ARIMA predictions on test dates
    p_test = predict_prophet(PROPHET_PATH, test_period)
    a_test = predict_arima(ARIMA_PATH, n_periods=len(test_period), start_after=split_date)
    
    return test_grid

if __name__ == "__main__":
    run()