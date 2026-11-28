import os
import sqlite3
from rapidfuzz import fuzz
from ftfy import fix_text

import numpy as np
import pandas as pd
import operator as op

#___________________________________________________
# Section 0 - Configuration
#___________________________________________________

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
DB_PATH = os.path.join(PROCESSED_DIR, "ttc_delays.db")

services = ['Subway']

#___________________________________________________
# Section 1 - Load and Clean Files, Save to Database
#___________________________________________________

def get_delay_data(RAW_DIR, services: list) -> pd.DataFrame: #   <---------------------------------------- need to re-do for single CSV, 1 file, 1 dataframe
    """Load TTC delay data from CSV file in directory to a dataframe"""
    dfs = []
    services = services
    for dirpath, _, files in os.walk(RAW_DIR):
        for filename in files:
            for service in services:
                if service in filename:
                    service_path = os.path.join(dirpath, filename)
                    service_df = pd.read_csv(service_path)
                    service_df['Service'] = service
                    dfs.append(service_df)
    combined = pd.concat(dfs, axis=0)
    combined['Year'] = pd.to_datetime(combined['Date']).dt.year
    combined['Month'] = pd.to_datetime(combined['Date']).dt.month
    combined['Day'] = pd.to_datetime(combined['Date']).dt.day
    combined.drop(combined.columns[0], axis=1, inplace=True)

    return combined


def get_delay_codes(RAW_DIR) -> pd.DataFrame:
    """Load TTC delay codes in directory to a dataframe"""
    for dirpath, _, files in os.walk(RAW_DIR):
        for filename in files:
            if 'code' in filename.lower():
                codes_path = os.path.join(dirpath, filename)
                codes_df = pd.read_csv(codes_path)
    return codes_df


def tag_passenger_rltd_delays(delay_codes: pd.DataFrame) -> pd.DataFrame:
    passenger_related = [
        'passenger', 'assault', 'injured', 'ill','customer',
        'graffiti','security','patron','robbery'
        ]
    pattern = '|'.join(passenger_related)

    delay_codes['Passenger Related'] = delay_codes['DESCRIPTION'].str.contains(
        pattern, case=False, na=False
    )
    
    return delay_codes

CANONICAL_STATIONS = [
    "VAUGHAN METROPOLITAN CENTRE", "HIGHWAY 407", "PIONEER VILLAGE", "YORK UNIVERSITY",
    "FINCH WEST", "DOWNSVIEW PARK", "SHEPPARD WEST", "WILSON", "YORKDALE",
    "LAWRENCE WEST", "GLENCAIRN", "EGLINTON WEST", "ST CLAIR WEST", "DUPONT",
    "SPADINA", "ST GEORGE", "MUSEUM", "QUEENS PARK", "ST PATRICK", "OSGOODE",
    "ST ANDREW", "UNION", "KING", "QUEEN", "DUNDAS WEST", "DUNDAS", "COLLEGE",
    "WELLESLEY", "BLOOR-YONGE", "ROSEDALE", "SUMMERHILL", "ST CLAIR", "DAVISVILLE",
    "EGLINTON", "LAWRENCE", "YORK MILLS", "SHEPPARD-YONGE", "NORTH YORK CENTRE", "FINCH",
    "KIPLING", "ISLINGTON", "ROYAL YORK", "OLD MILL", "JANE", "RUNNYMEDE",
    "HIGH PARK", "KEELE", "LANSDOWNE", "DUFFERIN", "OSSINGTON", "CHRISTIE",
    "BATHURST", "BAY", "SHERBOURNE", "CASTLE FRANK", "BROADVIEW", "CHESTER",
    "PAPE", "DONLANDS", "GREENWOOD", "COXWELL", "WOODBINE", "MAIN STREET",
    "VICTORIA PARK", "WARDEN", "KENNEDY", "BAYVIEW", "BESSARION", "LESLIE", "DON MILLS",
]

STATION_ABBREVIATIONS = {
    "VMC": "VAUGHAN METROPOLITAN CENTRE",
    "VAUGHAN MC": "VAUGHAN METROPOLITAN CENTRE",
    "VAUGHAN METRO CENTRE": "VAUGHAN METROPOLITAN CENTRE",
    "NORTH YORK CTR": "NORTH YORK CENTRE",
    "N YORK CTR": "NORTH YORK CENTRE",
    "CEDARVALE": "EGLINTON WEST",  # Eglinton West station's newer name
    "KILPING": "KIPLING",           # known typo in the raw TTC data
    "LANDOWNE": "LANSDOWNE",        # known typo in the raw TTC data
    "WILSO": "WILSON",              # known typo in the raw TTC data
    "WISLON": "WILSON",             # known typo in the raw TTC data
}

def clean_station_names(delay_data: pd.DataFrame, CANONICAL_STATIONS: list) -> pd.DataFrame:
    """Clean station names"""
    for idx, row in delay_data.iterrows():
        x = row['Station']
        x = x.replace('STATION', '')
        matches = {}

        if x in (STATION_ABBREVIATIONS.keys()):
            delay_data.loc[idx, 'Cleaned Station'] = STATION_ABBREVIATIONS[x]

        else:
            for station in CANONICAL_STATIONS:
                test = fuzz.ratio(x, station)
                matches[station] = test

            best = max(matches, key=matches.get)
            delay_data.loc[idx, 'Cleaned Station'] = best
    
    return delay_data


def get_crime_data(RAW_DIR, tag: list) -> pd.DataFrame:
    """Load crime data from CSV file in directory to a dataframe"""
    for dirpath, _, files in os.walk(RAW_DIR):
        for filename in files:
            if tag in filename:
                data_path = os.path.join(dirpath, filename)
                df = pd.read_csv(data_path)
    return df

        
def get_crime_tables(crime_data: pd.DataFrame):
    """Break crime dataset into multiple tables for further cleaning"""
   
    spatial = pd.DataFrame(
        {'Area': crime_data['AREA_NAME'],
         'Geometry': crime_data['geometry'],
         'Population 2025': crime_data['POPULATION_2025']
         }
         )

    crime_data = crime_data.drop(['_id', 'geometry', 'POPULATION_2025'], axis=1)

    crime_rates = crime_data[
        ['AREA_NAME', 'HOOD_ID'] +
        [col for col in crime_data.columns if '_RATE_' in col]
    ]

    crime_counts = crime_data.drop([col for col in crime_data.columns if '_RATE_' in col], axis=1)

    return crime_counts, crime_rates, spatial


def wide_to_long(crime_data: pd.DataFrame) -> pd.DataFrame:
    """Reshape crime data table from wide to long format"""
    result = pd.melt(crime_data, id_vars=['AREA_NAME', 'HOOD_ID'])
    check = result['variable'].str.split('_', n=1, expand=True)

    result['Crime'] = check[0]

    if check.iloc[:,1].str.contains('RATE_').any():
        new = check.iloc[:,1].str.split('_', n=1, expand=True)
        result.rename(columns = {'value': 'Rate'}, inplace=True)
        result['Year'] = new[1]

    else:
        result.rename(columns = {'value': 'Count'}, inplace = True)
        result['Year'] = check[1]

    result = result.drop(['variable'], axis=1)
    result = result.iloc[:, [1, 0, 3, 2, 4]]
    return result


def innitialize_database(DB_PATH: str):
    """Create database"""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    return sqlite3.connect(DB_PATH)


def load_table(conn: sqlite3.Connection, df: pd.DataFrame, table_name: str):
    """Write dataframe to SQLite table"""
    df.to_sql(table_name, conn, if_exists='replace', index=False)


def to_snakecase(column_names: list) -> list:
    """Convert columns to snakecase for sqlite3"""
    snakes = []

    for column_name in column_names:
        column_name = column_name.lower()
        x = column_name.split(' ')
        x = '_'.join(x)
        snakes.append(x)

    return snakes


def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Fix encoding errors for string columns"""
    string_cols = df.select_dtypes(include = ['object', 'string']).columns

    for col in string_cols:
        if 'code' not in col:
            df[col] = df[col].apply(
                lambda x: fix_text(x).strip().title()
                if isinstance(x, str)
                else x
            )

    return df


def standardize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize strings and column headers of dataframe"""
    column_names = to_snakecase(df.columns)
    df.columns = column_names

    cleaned_text_df = clean_text(df)

    return cleaned_text_df

# THIS WILL BE IN MAIN FUNCTION---------------------------------------------------------

if __name__ == "__main__":
    delay_df = get_delay_data(RAW_DIR, services)
    delay_df = clean_station_names(delay_df, CANONICAL_STATIONS)
    codes = tag_passenger_rltd_delays(get_delay_codes(RAW_DIR))
    codes.columns = [col.title() for col in codes.columns]

    delays_w_tags = pd.merge(delay_df, codes, on= 'Code', how='left')
    delays_w_tags = delays_w_tags[
        [
        'Date', 'Year', 'Month', 'Day', 'Time', 'Station',
        'Cleaned Station', 'Code', 'Passenger Related',
        'Description', 'Min Delay', 'Min Gap', 'Bound',
        'Line', 'Vehicle', 'Service', '_Id'
        ]
     ]

    snake_names = to_snakecase(delays_w_tags.columns)
    delays_w_tags.columns = snake_names

    raw_crime = get_crime_data(RAW_DIR, 'crime')
    crime_counts, crime_rates, spatial = get_crime_tables(raw_crime)

    crime_counts = wide_to_long(crime_counts)
    crime_rates = wide_to_long(crime_rates)

    conn = innitialize_database(DB_PATH)

    dfs = [delays_w_tags, crime_counts, crime_rates, spatial]
    table_names = ['delays', 'crime_counts', 'crime_rates', 'spatial']

    for df, table_name in zip(dfs, table_names):
        final = standardize_df(df)
        load_table(conn, final, table_name)

    conn.commit()
    conn.close()
    
# THIS WILL BE IN MAIN FUNCTION---------------------------------------------------------


## TESTING BLOCK ## ---------------------------------------------------------------

# delay_df = get_delay_data(RAW_DIR, services)
# delay_df = clean_station_names(delay_df, CANONICAL_STATIONS)
# codes = tag_passenger_rltd_delays(get_delay_codes(RAW_DIR))
# codes.columns = [col.title() for col in codes.columns]

# delays_w_tags = pd.merge(delay_df, codes, on= 'Code', how='left')
# delays_w_tags = delays_w_tags[
#         [
#         'Date', 'Year', 'Month', 'Day', 'Time', 'Station',
#         'Cleaned Station', 'Code', 'Passenger Related',
#         'Description', 'Min Delay', 'Min Gap', 'Bound',
#         'Line', 'Vehicle', 'Service', '_Id',
#         ]
#      ]

# x = clean_text(delays_w_tags)


# print(x.head())


## TESTING BLOCK ## ---------------------------------------------------------------


# TO-DO (Next) <---------------

# Build database with sqlite3 to prep for EDA