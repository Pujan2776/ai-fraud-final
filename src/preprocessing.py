import pandas as pd
#  so we are writing a function to load the data . 
def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        print (f"[INFO] Data loaded succefully  with shapr {df.shape}")
        return df
    except Exception as e:
        print(f'[ERRPR] fAILED TO LOAD THE DATA : {e}')
        return None 
    

# now creating the function to clean up the data. for example ; dropping missing values and duplicate rows
def clean_data(df):

    original_shape = df.shape

    # droping the missing values and duplicate rows

    df = df.dropna()
    df = df.drop_duplicates()

    print (f"[INFO] Cleaned data ; {original_shape} to {df.shape}")
    return df


from sklearn.preprocessing import StandardScaler
def scale_features(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_tarnsform(X)
    return X_scaled


