import warnings, os
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import pickle
import yaml
import logging
print(np.__version__)

from prophet import Prophet
from pmdarima import auto_arima
from xgboost import XGBRegressor
import pmdarima as pm
import time
import joblib
from pathlib import Path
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


def make_future(last_date, n_weeks):
    # return [last_date + pd.Timedelta(days = 7*(i+1) )for i in range(n)]
    start = (pd.to_datetime(last_date) + pd.Timedelta(days=7)).normalize()
    # Use Monday weekly freq; adjust to match your dataset if needed
    return pd.date_range(start=start, periods=n_weeks, freq="W-MON")
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
def train_global_prophet_on_train(agg_df:pd.DataFrame, save_path: Path)->pd.Series:
    """
    agg_df:columns ['week_start', 'qty_sold'] aggregated all across store-sku
    returns prophet forecast for fut dates as pandas as series

    """
    dfp = agg_df.rename(columns={'week_start':'ds','qty_sold':'y'})
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=True)
    m.fit(dfp)

    #Save model in pickle
    ensure_dir(save_path.parent)
    with open(save_path, "wb") as f:
        pickle.dump(m, f)

    # future = pd.DataFrame({"ds":fut_dates})
    # fc = m.predict(future)
    # yhat = pd.Series(fc['yhat'].values, index=pd.to_datetime(fc['ds']))
    # return yhat

def predict_prophet(m: Prophet, dates: pd.DatetimeIndex) -> pd.Series:
    future = pd.DataFrame({"ds": pd.to_datetime(dates)})
    fc = m.predict(future)
    return pd.Series(fc["yhat"].values, index=pd.to_datetime(fc["ds"]))
    
def train_global_arima_on_train(agg_df:pd.DataFrame, save_path: Path)-> pd.Series:

    """
    Train auto arima on agrregated series; return forecast series length=fut_periods

    """
    ts = agg_df.set_index("week_start")['qty_sold'].asfreq("W-MON")  #ensure weekly freq
    ts.fillna(0.0)

    model = auto_arima(ts, seasonal=False, m=52, stepwise=True, suppress_warnings=True, error_action="ignore")
    #Save
    ensure_dir(save_path.parent)
    joblib.dump(model, save_path)
    # pm.arima.save_arima(model, save_path)

    # fc = model.predict(n_periods= fut_periods)
    # fut_index = pd.date_range(start=ts.index[-1] + pd.Timedelta(days=7), periods=fut_periods, freq="W-MON")
    # return pd.Series(fc, index=fut_index)

def predict_arima(model, n_periods: int, start_after: pd.Timestamp) -> pd.Series:
    fc = model.predict(n_periods=n_periods)
    fut_index = pd.date_range(start=pd.to_datetime(start_after) + pd.Timedelta(days=7),
                              periods=n_periods, freq="W-MON")
    return pd.Series(fc, index=fut_index)
def impute_lags(df):
    lag_cols = [c for c in df.columns if c.startswith(('lags_','ma_'))]
    
    def impute_group(g):
        #Compute per-SKU historical median ignoring  NaNs
        median = g[lag_cols].median(skipna = True)
        return g.fillna(median)
    df = df.groupby(['store_id','sku_id'], group_keys=False).apply(impute_group)
    return df

def train_global_xgb_on_train(feat_hist: pd.DataFrame, save_path: Path, test_weeks:int) -> XGBRegressor:
    
    """
    Train ONE global XGB on all store-sku weekly rows using only lightweight, future-available features.
    Assumes feat_hist has columns: ['store_id','sku_id','week_start','qty_sold', ...]
    """
    
    feat_hist = feat_hist.dropna().copy()
    last = feat_hist["week_start"].max()
    split_date = last - pd.Timedelta(weeks=test_weeks)

    train_df = feat_hist[feat_hist["week_start"] <= split_date]
    train_df = encode_ids(train_df)
    test_df = feat_hist[feat_hist["week_start"] > split_date]
    cols = [c for c in train_df.columns if c.startswith(('lag_','ma_'))] + ['store_enc','sku_enc','weekofyear', 'month','is_promo','discount_pct']
    X_train = train_df[cols]
    y_train = train_df['qty_sold']
    # X_test = test_df[cols]
    # y_test = test_df['qty_sold']
    model = XGBRegressor(
        n_estimators=600,
        learning_rate = 0.05,
        max_depth = 8,
        subsample = 0.9,
        colsample_bytree = 0.9,
        reg_alpha = 0.0,
        reg_lambda = 1.0,
        random_state = 42,
        tree_method = "hist",


    )
    model.fit(X_train, y_train)
    ensure_dir(save_path.parent)
    # y_pred_train = model.predict(X_train)
    # y_pred_train= np.maximum(y_pred_train, 0.0)
    model.save_model(str(save_path))
   
    return model




def run():
    start = time.time()
    BASE_DIR = Path(__file__).resolve().parent.parent
    params_path = BASE_DIR / "../params.yaml"
    params = load_params(params_path)

    #inputs
    test_weeks = int(params['model_building']['test_weeks'])
    PREPROCESSED = params["data_preprocessing"]["preprocessed_folder"]
    PREPROCESSED_DATA_PATH = BASE_DIR / PREPROCESSED
    # prophet_path = f'../././models/prophets'
    # PROPHET_PATH = BASE_DIR / prophet_path
    # print(PROPHET_PATH)
    # arima_path = f'../././models/arimas'
    # ARIMA_PATH = BASE_DIR / arima_path
    # xgb_path = f'../././models/xgbs'
    # XGB_PATH = BASE_DIR / xgb_path
    # model paths (use your params if present; else defaults)
    PROPHET_PATH = BASE_DIR / params.get("models", {}).get("prophet", "models/global/prophet_model.pkl")
    ARIMA_PATH   = BASE_DIR / params.get("models", {}).get("arima",   "models/global/arima_model.pkl")
    XGB_PATH     = BASE_DIR / params.get("models", {}).get("xgb",     "models/global/xgb_model.json")


    #Weights for ensemble
    w_prophet = float(params.get("ensemble",{}).get("prophet_w", 0.2))
    w_arima   = float(params.get("ensemble", {}).get("arima_w",   0.2))
    w_xgb     = float(params.get("ensemble", {}).get("xgb_w",     0.6))
    w_sum = w_prophet + w_arima + w_xgb
    w_prophet, w_arima, w_xgb = w_prophet / w_sum, w_arima / w_sum, w_xgb / w_sum

    #Load Features
    feat_path = PREPROCESSED_DATA_PATH / "features_store_sku_week.csv"
    feat = pd.read_csv(feat_path, parse_dates=["week_start"]).sort_values(["store_id", "sku_id", "week_start"])
    print(feat.columns)
    # last date & future horizon
    last = feat["week_start"].max()
    fut = make_future(last, test_weeks)  # DatetimeIndex
    split_date = last - pd.Timedelta(weeks=test_weeks)
    
    #--------Aggregate train series for Prophet and ARIMA
    agg_train = (
        feat[feat['week_start'] <= split_date]
        .groupby('week_start', as_index=False)['qty_sold']
        .sum()
        .sort_values("week_start")
    )
    # ---- Train global Prophet & ARIMA on TRAIN only
    prophet_model = train_global_prophet_on_train(agg_train, PROPHET_PATH)
    arima_model = train_global_arima_on_train(agg_train, ARIMA_PATH)
   # ---- Train global XGB on TRAIN only (with validation on TEST)
    xgb_model = train_global_xgb_on_train(feat, XGB_PATH,test_weeks)
if __name__ == "__main__":
    run()
    # #----------------------BUild prediction grid----------------
    
    # uniq = feat[['store_id', 'sku_id','weekofyear', 'month','is_promo','discount_pct', 'weekofyear', 'month', 'year', 'lag_1', 'lag_2','lag_4', 'lag_8', 'ma_4', 'ma_8']].drop_duplicates().reset_index(drop=True)
    # grid = uniq.assign(key=1).merge(pd.DataFrame({"week_start":fut, "key":1}), on="key").drop(columns="key")
    # grid = encode_ids(grid)
    # # X_fut = grid[['weekofyear', 'month','is_promo','discount_pct', 'lag_1', 'lag_2','lag_4', 'lag_8', 'ma_4', 'ma_8']].values
    # cols = [c for c in feat.columns if c.startswith(('lag_','ma_'))] + ['weekofyear', 'month','is_promo','discount_pct']
    # X_fut_df = feat[cols]
    # X_fut = feat[cols].values
    # # y_test = test_df['qty_sold']
    # print(X_fut.shape)
    # xgb_pred  =xgb_model.predict(X_fut)
    # grid["xgb_pred"] = np.maximum(xgb_pred, 0.0)

    # # attach global Prophet/ARIMA signals by date
    # grid["p_global"] = grid["week_start"].map(prophet_fut).astype(float)
    # grid["a_global"] = grid["week_start"].map(arima_fut).astype(float)

    # # ----------------- Ensemble per row -----------------
    # # Option: variance-based weights could be unstable when signals differ in scale.
    # # We'll use normalized weights from params and scale Prophet/ARIMA to XGB's recent level per SKU.
    # # Simple scale alignment: ratio of recent SKU avg to recent global avg.
    # # Compute recent 8-week average per SKU and global:
    # hist_recent = feat[feat["week_start"] > (last - pd.Timedelta(weeks=8))]
    # sku_avg = hist_recent.groupby(["store_id", "sku_id"])["qty_sold"].mean().rename("sku_recent_avg")
    # grid = grid.merge(sku_avg.reset_index(), on=["store_id", "sku_id"], how="left")
    # grid["sku_recent_avg"] = grid["sku_recent_avg"].fillna(hist_recent["qty_sold"].mean())
    # glob_recent_avg = hist_recent["qty_sold"].mean()
    # # Avoid div-by-zero
    # scale = np.where(glob_recent_avg > 1e-6, grid["sku_recent_avg"] / glob_recent_avg, 1.0)
    # p_scaled = grid["p_global"].values * scale
    # a_scaled = grid["a_global"].values * scale

    # # Final blended forecast
    # yhat = w_xgb * grid["xgb_pred"].values + w_prophet * p_scaled + w_arima * a_scaled

    # yhat = np.maximum(yhat, 0.0)

    # # ----------------- Output -----------------
    # out = grid[["week_start", "store_id", "sku_id"]].copy()
    # out["forecast_qty"] = np.round(yhat.astype(float), 2)
    # out["model"] = "global_ensemble_P+ARIMA+XGB"
    # out = out.sort_values(["store_id", "sku_id", "week_start"])

    # out_path = PREPROCESSED_DATA_PATH / "forecast_store_sku_week.csv"
    # out.to_csv(out_path, index=False)

    # end = time.time()
    # print(f"✅ Wrote: {out_path}")
    # print(f"⏳ Elapsed time: {end - start:.2f} seconds")



# def run():
#     BASE_DIR = Path(__file__).resolve().parent.parent
#     params_path = '../params.yaml'
#     PARAMS_PATH = BASE_DIR / params_path
#     params = load_params(PARAMS_PATH)
#     print(params)
#     BASE_DIR = Path(__file__).resolve().parent.parent  # project root
#     test_weeks = params['model_building']['test_weeks']
#     PREPROCESSED = params['data_preprocessing']['preprocessed_folder']
#     PREPROCESSED_DATA_PATH = BASE_DIR / PREPROCESSED
#     feat = pd.read_csv(f'{PREPROCESSED_DATA_PATH}/features_store_sku_week.csv', parse_dates=['week_start']).sort_values(['store_id','sku_id','week_start'])
#     #Last date
#     last = feat['week_start'].max()
#     fut = make_future(last, test_weeks)

#     rows = []
#     for (s,k), g in feat.groupby(['store_id','sku_id']):
#         print(s,k)
#         prophet_path = f'../././models/prophets'
#         PROPHET_PATH = BASE_DIR / prophet_path
#         arima_path = f'../././models/arimas'
#         ARIMA_PATH = BASE_DIR / arima_path
#         xgb_path = f'../././models/xgbs'
#         XGB_PATH = BASE_DIR / xgb_path
#         hist = g[['week_start','qty_sold']]
#         if len(hist) < 12:
#             base = g['ma_8'].iloc[-1] if not np.isnan(g['ma_8'].iloc[-1]) else g['ma_4'].iloc[-1]
#             base=1.0 if pd.isna(base) else base
#             for w in fut:
#                 rows.append({'week_start':w.date().isoformat(),'store_id':s,'sku_id':k,'forecast_qty':round(float(base),2),'model':'fallback_ma'})
#                 continue

#         try:
#             p = prophet_fc(hist, fut,s,k,test_weeks,PROPHET_PATH)
#         except Exception as e:
#             p=np.zeros(len(fut))
#         try:
#             a=arima_fc(hist, fut,s,k,ARIMA_PATH)
#         except Exception as e: 
#             a=np.zeros(len(fut))
#         try: 
#             x=xgb_fc(g, fut,s,k,XGB_PATH)
#         except Exception as e: 
#             x=np.zeros(len(fut))
#         var=np.array([np.var(p)+1e-6,np.var(a)+1e-6,np.var(x)+1e-6])
#         wts=var/var.sum()
#         yhat=(np.vstack([p,a,x]).T * wts.reshape(1,-1)).sum(axis=1)
#         yhat=np.maximum(yhat,0.0)

#         for wd, yh in zip(fut, yhat):
#             rows.append({'week_start':wd.date().isoformat(),'store_id':s,'sku_id':k,'forecast_qty':round(float(yh),2),'model':'ensemble_P+ARIMA+XGB'})
#     fc=pd.DataFrame(rows); fc.to_csv(f'{PREPROCESSED_DATA_PATH}/forecast_store_sku_week.csv', index=False)
# if __name__=='__main__': 
#     start = time.time()
#     fc = run()
#     end = time.time()
#     print(f"⏳ Elapsed time: {end - start:.2f} seconds")